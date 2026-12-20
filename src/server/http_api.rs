use super::admission::{
    engine_loop, unix_timestamp, AppState, HttpRequestOutcome, InflightGuard, ServerMetrics,
    SharedEngineMetrics, SUBMISSION_QUEUE_CAPACITY,
};
use super::openai_types::{
    logprobs_output, logprobs_param, reject_unsupported_params, stop_sequences, ApiError,
    ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, GenerationResult, LogprobsOutput,
    PreparedGenerationRequest, Usage,
};
use super::sse::{stream_response, stream_response_multi, StreamContext, StreamKind};
use super::templates::build_chat_prompt;
use crate::config::EngineConfig;
use crate::error::EngineError;
use crate::tokenizer::{build_tokenizer, TokenizerTrait};
use crate::types::GenerationParams;
use crate::InferenceEngine;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

/// 为单个生成结果构造 logprobs 响应块（请求未启用时为 None）。
fn choice_logprobs(
    state: &Arc<AppState>,
    result: &GenerationResult,
    k: usize,
) -> Option<LogprobsOutput> {
    result
        .logprobs
        .as_ref()
        .map(|lps| logprobs_output(lps, state.tokenizer.as_ref(), k))
}

/// 根据配置创建 router（构造默认引擎并启动引擎循环）
///
/// 必须在 tokio 运行时内调用（后台引擎循环经由 `tokio::spawn` 启动）。
pub fn create_router(config: EngineConfig) -> Result<Router, EngineError> {
    let engine = InferenceEngine::new(config.clone())?;
    create_router_with_engine(config, engine)
}

/// 使用预先构造的引擎创建 router（用于测试注入自定义执行器）
///
/// 必须在 tokio 运行时内调用。
pub fn create_router_with_engine(
    config: EngineConfig,
    engine: InferenceEngine,
) -> Result<Router, EngineError> {
    let (router, _shutdown_tx) = create_router_with_engine_and_shutdown(config, engine)?;
    Ok(router)
}

/// 创建 router 并返回 shutdown 广播触发端。
///
/// 对返回的 sender `send(true)` 会令引擎循环取消在途请求并关闭准入。
/// 同步 backend step 不能被中断；HTTP 网络排空没有 deadline。
/// 引擎循环自身持有保活 sender 克隆，仅显式 `send(true)` 触发
/// shutdown；单纯 drop 该句柄不会误触发（router 可先于流式响应体析构）。
pub fn create_router_with_engine_and_shutdown(
    config: EngineConfig,
    engine: InferenceEngine,
) -> Result<(Router, watch::Sender<bool>), EngineError> {
    config.validate()?;
    let tokenizer: Arc<dyn TokenizerTrait> = Arc::from(build_tokenizer(&config)?);
    let (submit_tx, submit_rx) = mpsc::channel(SUBMISSION_QUEUE_CAPACITY);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let engine_metrics = Arc::new(SharedEngineMetrics::default());
    let engine_metrics_loop = engine_metrics.clone();
    // 保活 sender 由引擎循环自身持有：通道只在显式 send(true) 时置位。
    // （若把保活 sender 放在 AppState，router 先于响应体流析构——如
    // oneshot 测试——sender 全 drop 会被 has_changed 的 Err 误读为 shutdown。）
    let shutdown_keepalive = shutdown_tx.clone();
    tokio::spawn(engine_loop(
        engine,
        submit_rx,
        engine_metrics_loop,
        shutdown_rx,
        shutdown_keepalive,
    ));

    let state = Arc::new(AppState {
        config,
        submit_tx,
        metrics: Arc::new(ServerMetrics::default()),
        engine_metrics,
        response_counter: Arc::new(AtomicU64::new(1)),
        tokenizer,
    });

    let router = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .fallback(not_found)
        .with_state(state);

    Ok((router, shutdown_tx))
}

async fn healthz() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

/// 就绪探针：仅当引擎循环仍在运行时返回 ready。
async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    if state.submit_tx.is_closed() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "not_ready" })),
        )
            .into_response()
    } else {
        Json(serde_json::json!({ "status": "ready" })).into_response()
    }
}

async fn not_found(uri: Uri) -> ApiError {
    ApiError::NotFound(format!("unknown route: {}", uri.path()))
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = format!(
        "{}{}",
        state.metrics.render(),
        state.engine_metrics.render()
    );
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4"),
        )],
        body,
    )
        .into_response()
}

async fn completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let _guard = InflightGuard::new(&state.metrics);
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let Json(request) = match body {
        Ok(json) => json,
        Err(rejection) => {
            _guard.outcome.record_error();
            return ApiError::BadRequest(rejection.body_text()).into_response();
        }
    };

    let prepared = match prepare_completion_request(&state, request) {
        Ok(prepared) => prepared,
        Err(err) => {
            _guard.outcome.record_api_error(&err);
            return err.into_response();
        }
    };

    respond_generation(&state, StreamKind::Completion, "cmpl", prepared, _guard).await
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let _guard = InflightGuard::new(&state.metrics);
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let Json(request) = match body {
        Ok(json) => json,
        Err(rejection) => {
            _guard.outcome.record_error();
            return ApiError::BadRequest(rejection.body_text()).into_response();
        }
    };

    let prepared = match prepare_chat_request(&state, request) {
        Ok(prepared) => prepared,
        Err(err) => {
            _guard.outcome.record_api_error(&err);
            return err.into_response();
        }
    };

    respond_generation(&state, StreamKind::Chat, "chatcmpl", prepared, _guard).await
}

/// completions 与 chat_completions 共用的生成/响应流程。
async fn respond_generation(
    state: &Arc<AppState>,
    kind: StreamKind,
    id_prefix: &str,
    prepared: PreparedGenerationRequest,
    inflight: InflightGuard,
) -> Response {
    if prepared.stream {
        // 流式：为每个候选提交并 fan-in 为单一 SSE 流；guards 随流持有，
        // 流 drop（client 断开）时全部候选被主动取消。
        let mut streams = Vec::with_capacity(prepared.n);
        let mut guards = Vec::with_capacity(prepared.n);
        let mut prompt_tokens = 0;
        for _ in 0..prepared.n {
            match state
                .submit(
                    &prepared.prompt,
                    prepared.params.clone(),
                    true,
                    inflight.outcome.clone(),
                )
                .await
            {
                Ok((admission, events, guard)) => {
                    if streams.is_empty() {
                        prompt_tokens = admission.prompt_tokens;
                    }
                    streams.push(events);
                    guards.push(guard);
                }
                Err(err) => {
                    // n>1 部分准入失败：drop 已收集的 guards → 主动取消
                    // 已准入候选，不再等下一次 chunk send 失败回收。
                    drop(guards);
                    inflight.outcome.record_api_error(&err);
                    return err.into_response();
                }
            }
        }
        state
            .metrics
            .streaming_requests_total
            .fetch_add(1, Ordering::Relaxed);
        let k = prepared.params.logprobs.unwrap_or(1);
        let ctx = StreamContext {
            state,
            kind,
            id_prefix,
            model: &prepared.model,
            prompt_tokens,
            k,
            inflight,
        };
        if prepared.n == 1 {
            stream_response(
                ctx,
                streams.pop().expect("n == 1 has exactly one stream"),
                guards.pop().expect("n == 1 has exactly one guard"),
            )
        } else {
            stream_response_multi(ctx, streams, guards)
        }
    } else if prepared.n == 1 {
        let k = prepared.params.logprobs.unwrap_or(1);
        match state
            .generate(&prepared.prompt, prepared.params, inflight.outcome.clone())
            .await
        {
            Ok(generated) => match kind {
                StreamKind::Completion => {
                    let logprobs = choice_logprobs(state, &generated, k);
                    let response_usage = usage(&generated);
                    Json(CompletionResponse {
                        id: state.next_id(id_prefix),
                        object: "text_completion",
                        created: unix_timestamp(),
                        model: prepared.model,
                        choices: vec![CompletionChoice {
                            text: generated.text,
                            index: 0,
                            finish_reason: generated.finish_reason,
                            logprobs,
                        }],
                        usage: response_usage,
                    })
                    .into_response()
                }
                StreamKind::Chat => {
                    let logprobs = choice_logprobs(state, &generated, k);
                    let response_usage = usage(&generated);
                    Json(ChatCompletionResponse {
                        id: state.next_id(id_prefix),
                        object: "chat.completion",
                        created: unix_timestamp(),
                        model: prepared.model,
                        choices: vec![ChatCompletionChoice {
                            index: 0,
                            message: ChatMessage {
                                role: "assistant".to_string(),
                                content: generated.text,
                            },
                            finish_reason: generated.finish_reason,
                            logprobs,
                        }],
                        usage: response_usage,
                    })
                    .into_response()
                }
            },
            Err(err) => {
                inflight.outcome.record_api_error(&err);
                err.into_response()
            }
        }
    } else {
        // 非流式 n>1：并行生成 n 个候选，响应含 n 个 choices
        match generate_many(state, &prepared, &inflight.outcome).await {
            Ok(generated) => {
                match kind {
                    StreamKind::Completion => {
                        let response_usage = usage_multi(&generated);
                        let k = prepared.params.logprobs.unwrap_or(1);
                        Json(CompletionResponse {
                            id: state.next_id(id_prefix),
                            object: "text_completion",
                            created: unix_timestamp(),
                            model: prepared.model,
                            choices: generated
                                .into_iter()
                                .enumerate()
                                .map(|(i, g)| CompletionChoice {
                                    text: g.text,
                                    index: i as u32,
                                    finish_reason: g.finish_reason,
                                    logprobs: g.logprobs.as_ref().map(|lps| {
                                        logprobs_output(lps, state.tokenizer.as_ref(), k)
                                    }),
                                })
                                .collect(),
                            usage: response_usage,
                        })
                        .into_response()
                    }
                    StreamKind::Chat => {
                        let response_usage = usage_multi(&generated);
                        let k = prepared.params.logprobs.unwrap_or(1);
                        Json(ChatCompletionResponse {
                            id: state.next_id(id_prefix),
                            object: "chat.completion",
                            created: unix_timestamp(),
                            model: prepared.model,
                            choices: generated
                                .into_iter()
                                .enumerate()
                                .map(|(i, g)| ChatCompletionChoice {
                                    index: i as u32,
                                    message: ChatMessage {
                                        role: "assistant".to_string(),
                                        content: g.text,
                                    },
                                    finish_reason: g.finish_reason,
                                    logprobs: g.logprobs.as_ref().map(|lps| {
                                        logprobs_output(lps, state.tokenizer.as_ref(), k)
                                    }),
                                })
                                .collect(),
                            usage: response_usage,
                        })
                        .into_response()
                    }
                }
            }
            Err(err) => {
                inflight.outcome.record_api_error(&err);
                err.into_response()
            }
        }
    }
}

/// OpenAI `n` 候选数的上限（架构练习默认 16，避免无界资源占用）。
pub(super) const MAX_CANDIDATES: usize = 16;

fn prepare_completion_request(
    state: &AppState,
    request: CompletionRequest,
) -> Result<PreparedGenerationRequest, ApiError> {
    reject_unsupported_params(&request.unsupported)?;
    let prompt = validate_prompt(request.prompt)?;
    Ok(PreparedGenerationRequest {
        model: resolve_model(state, request.model)?,
        prompt,
        params: generation_params(
            request.max_tokens,
            request.temperature,
            request.top_p,
            stop_sequences(request.stop),
            logprobs_param(request.logprobs)?,
            request.priority,
        )?,
        stream: request.stream.unwrap_or(false),
        n: candidate_count(request.n)?,
    })
}

fn prepare_chat_request(
    state: &AppState,
    request: ChatCompletionRequest,
) -> Result<PreparedGenerationRequest, ApiError> {
    reject_unsupported_params(&request.unsupported)?;
    if request.messages.is_empty() {
        return Err(ApiError::BadRequest(
            "messages must not be empty".to_string(),
        ));
    }
    for message in &request.messages {
        if !matches!(message.role.as_str(), "system" | "user" | "assistant") {
            return Err(ApiError::BadRequest(format!(
                "invalid role '{}': expected one of system, user, assistant",
                message.role
            )));
        }
    }

    let prompt = validate_prompt(build_chat_prompt(
        &state.config.tokenizer.kind,
        &request.messages,
    ))?;

    Ok(PreparedGenerationRequest {
        model: resolve_model(state, request.model)?,
        prompt,
        params: generation_params(
            request.max_tokens,
            request.temperature,
            request.top_p,
            stop_sequences(request.stop),
            logprobs_param(request.logprobs)?,
            request.priority,
        )?,
        stream: request.stream.unwrap_or(false),
        n: candidate_count(request.n)?,
    })
}

/// 校验请求的 model 字段：缺省时使用配置的模型名，
/// 显式指定但不匹配时返回 404（OpenAI 惯例）。
fn resolve_model(state: &AppState, requested: Option<String>) -> Result<String, ApiError> {
    match requested {
        Some(name) if name == state.config.serving.model_name => Ok(name),
        Some(name) => Err(ApiError::NotFound(format!("model '{name}' not found"))),
        None => Ok(state.config.serving.model_name.clone()),
    }
}

pub(super) fn generation_params(
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Vec<String>,
    logprobs: Option<usize>,
    priority: Option<u8>,
) -> Result<GenerationParams, ApiError> {
    // 缺省值即 greedy（后端当前唯一支持的生成模式）；显式传入其他
    // 采样参数的请求会在 submit 阶段以 400 拒绝，而非静默降级。
    let params = GenerationParams {
        max_tokens: max_tokens.unwrap_or(16),
        temperature: temperature.unwrap_or(0.0),
        top_p: top_p.unwrap_or(1.0),
        stop,
        logprobs,
        // priority 直接透传（PSERV-112），缺省 0。
        priority: priority.unwrap_or(0),
    };
    params
        .validate()
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    Ok(params)
}

fn validate_prompt(prompt: String) -> Result<String, ApiError> {
    if prompt.trim().is_empty() {
        Err(ApiError::BadRequest("prompt must not be empty".to_string()))
    } else {
        Ok(prompt)
    }
}

/// n 候选数解析与校验（OpenAI `n`，默认 1，上限 [`MAX_CANDIDATES`]）。
fn candidate_count(n: Option<u32>) -> Result<usize, ApiError> {
    let n = n.unwrap_or(1) as usize;
    if n == 0 {
        return Err(ApiError::BadRequest("n must be at least 1".to_string()));
    }
    if n > MAX_CANDIDATES {
        return Err(ApiError::BadRequest(format!(
            "n must be at most {MAX_CANDIDATES}"
        )));
    }
    Ok(n)
}

/// n 个候选的聚合 usage：prompt 只计一次，completion 为各候选之和。
fn usage_multi(results: &[GenerationResult]) -> Usage {
    let prompt = results.first().map(|r| r.prompt_tokens).unwrap_or(0);
    let completion = results.iter().map(|r| r.completion_tokens).sum();
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
    }
}

/// 非流式 n：并行生成 n 个候选；任一候选失败即整体失败。
async fn generate_many(
    state: &Arc<AppState>,
    prepared: &PreparedGenerationRequest,
    outcome: &Arc<HttpRequestOutcome>,
) -> Result<Vec<GenerationResult>, ApiError> {
    let mut set = JoinSet::new();
    for _ in 0..prepared.n {
        let state = state.clone();
        let prompt = prepared.prompt.clone();
        let params = prepared.params.clone();
        let outcome = outcome.clone();
        set.spawn(async move { state.generate(&prompt, params, outcome).await });
    }
    let mut generated = Vec::with_capacity(prepared.n);
    while let Some(result) = set.join_next().await {
        match result {
            Ok(Ok(g)) => generated.push(g),
            Ok(Err(err)) => {
                // 任一候选失败即整体失败：显式取消剩余候选，避免它们继续占用
                // 调度器序列槽位与 KV，直到自然完成。
                set.abort_all();
                return Err(err);
            }
            Err(join_err) => {
                set.abort_all();
                return Err(ApiError::internal(format!(
                    "candidate task failed: {join_err}"
                )));
            }
        }
    }
    Ok(generated)
}

fn usage(result: &GenerationResult) -> Usage {
    Usage {
        prompt_tokens: result.prompt_tokens,
        completion_tokens: result.completion_tokens,
        total_tokens: result.prompt_tokens + result.completion_tokens,
    }
}
