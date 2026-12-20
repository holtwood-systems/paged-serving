use super::admission::{
    unix_timestamp, AppState, InflightGuard, RequestEvent, RequestEvents, RequestGuard,
};
use super::openai_types::{completed_error, logprobs_output_at, ApiError, LogprobsOutput, Usage};
use crate::types::FinishReason;
use async_stream::stream;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{stream::SelectAll, StreamExt};
use std::convert::Infallible;
use std::sync::Arc;

/// SSE payload 的公共元数据（避免逐方法重复的 id/created/model 参数）。
struct SseMeta<'a> {
    id: &'a str,
    created: u64,
    model: &'a str,
}

/// 流式响应的两种载荷形状。
#[derive(Clone, Copy)]
pub(super) enum StreamKind {
    Completion,
    Chat,
}

impl StreamKind {
    /// 单 choice 的中间 chunk（`n == 1` 特例）。
    fn chunk_payload(
        &self,
        meta: &SseMeta,
        chunk: &str,
        logprobs: Option<&LogprobsOutput>,
    ) -> serde_json::Value {
        self.multi_chunk_payload(meta, 1, 0, chunk, logprobs)
    }

    /// `n` 候选的中间 chunk：n 个 choice，仅事件来源 `index` 携带增量。
    fn multi_chunk_payload(
        &self,
        meta: &SseMeta,
        n: usize,
        index: usize,
        chunk: &str,
        logprobs: Option<&LogprobsOutput>,
    ) -> serde_json::Value {
        let object = match self {
            StreamKind::Completion => "text_completion",
            StreamKind::Chat => "chat.completion.chunk",
        };
        let id = meta.id;
        let created = meta.created;
        let model = meta.model;
        let logprobs_value = logprobs
            .map(serde_json::to_value)
            .transpose()
            .unwrap_or(None);
        let choices: Vec<serde_json::Value> = (0..n)
            .map(|i| {
                let mut choice = match self {
                    StreamKind::Completion if i == index => serde_json::json!({
                        "text": chunk, "index": i, "finish_reason": serde_json::Value::Null
                    }),
                    StreamKind::Completion => serde_json::json!({
                        "text": "", "index": i, "finish_reason": serde_json::Value::Null
                    }),
                    StreamKind::Chat if i == index => serde_json::json!({
                        "index": i, "delta": {"content": chunk}, "finish_reason": serde_json::Value::Null
                    }),
                    StreamKind::Chat => serde_json::json!({
                        "index": i, "delta": {}, "finish_reason": serde_json::Value::Null
                    }),
                };
                if i == index {
                    if let Some(lp) = &logprobs_value {
                        choice["logprobs"] = lp.clone();
                    }
                }
                choice
            })
            .collect();
        serde_json::json!({
            "id": id,
            "object": object,
            "created": created,
            "model": model,
            "choices": choices,
        })
    }

    /// 单 choice 的终止 chunk（`n == 1` 特例）。
    fn final_payload(
        &self,
        id: &str,
        created: u64,
        model: &str,
        usage: &Usage,
        finish_reason: &str,
    ) -> serde_json::Value {
        self.multi_final_payload(id, created, model, &[finish_reason], usage)
    }

    /// `n` 候选的终止 chunk：n 个 finish_reason + 聚合 usage。
    fn multi_final_payload(
        &self,
        id: &str,
        created: u64,
        model: &str,
        finish_reasons: &[&str],
        usage: &Usage,
    ) -> serde_json::Value {
        let object = match self {
            StreamKind::Completion => "text_completion",
            StreamKind::Chat => "chat.completion.chunk",
        };
        let choices: Vec<serde_json::Value> = finish_reasons
            .iter()
            .enumerate()
            .map(|(i, finish_reason)| match self {
                StreamKind::Completion => serde_json::json!({
                    "text": "", "index": i, "finish_reason": finish_reason
                }),
                StreamKind::Chat => serde_json::json!({
                    "index": i, "delta": {}, "finish_reason": finish_reason
                }),
            })
            .collect();
        let mut payload = serde_json::json!({
            "id": id,
            "object": object,
            "created": created,
            "model": model,
            "choices": choices,
        });
        payload["usage"] = serde_json::json!({
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        });
        payload
    }
}

/// 流式响应的公共上下文（把参数数收敛到 clippy 上限内）。
pub(super) struct StreamContext<'a> {
    pub(super) state: &'a Arc<AppState>,
    pub(super) kind: StreamKind,
    pub(super) id_prefix: &'a str,
    pub(super) model: &'a str,
    pub(super) prompt_tokens: usize,
    pub(super) k: usize,
    pub(super) inflight: InflightGuard,
}

/// token 级流式响应：随引擎循环推送的事件逐片段发送，
/// 首字节延迟 = 首 token 生成时间（而非完整生成时间）。
pub(super) fn stream_response(
    ctx: StreamContext<'_>,
    mut events: RequestEvents,
    guard: RequestGuard,
) -> Response {
    let StreamContext {
        state,
        kind,
        id_prefix,
        model,
        prompt_tokens,
        k,
        inflight,
    } = ctx;
    let id = state.next_id(id_prefix);
    let created = unix_timestamp();
    let model = model.to_string();
    let tokenizer = state.tokenizer.clone();
    Sse::new(stream! {
        // 持有请求 guard 覆盖流的整个生命周期：client 断开 → stream drop
        // → guard Drop 置位取消信号，engine loop 下一步检出（主动取消）。
        let _guard = guard;
        let _inflight = inflight;
        let mut failure: Option<ApiError> = None;
        let mut terminated = false;
        // 已发送文本的字节偏移，供每个 chunk 的 logprobs.text_offset 续算。
        let mut emitted_offset = 0usize;
        while let Some(event) = events.recv().await {
            match event {
                RequestEvent::Chunk(chunk, logprobs) => {
                    let chunk_len = chunk.len();
                    let lp_out = logprobs.as_ref().map(|lp| {
                        logprobs_output_at(
                            std::slice::from_ref(lp),
                            tokenizer.as_ref(),
                            k,
                            emitted_offset,
                        )
                    });
                    let meta = SseMeta {
                        id: &id,
                        created,
                        model: &model,
                    };
                    yield Ok::<Event, Infallible>(Event::default()
                        .data(kind.chunk_payload(&meta, &chunk, lp_out.as_ref()).to_string()));
                    emitted_offset += chunk_len;
                }
                RequestEvent::Done(completed) => {
                    terminated = true;
                    if completed.success {
                        let usage = Usage {
                            prompt_tokens,
                            completion_tokens: completed.output_tokens.len(),
                            total_tokens: prompt_tokens + completed.output_tokens.len(),
                        };
                        let finish_reason = completed
                            .finish_reason
                            .unwrap_or(FinishReason::Stop)
                            .as_str();
                        yield Ok::<Event, Infallible>(Event::default()
                            .data(kind.final_payload(&id, created, &model, &usage, finish_reason)
                                .to_string()));
                    } else {
                        failure = Some(completed_error(completed));
                    }
                    break;
                }
            }
        }
        if !terminated {
            // 通道关闭但从未收到终态（如引擎循环异常退出）：
            // 明确报错而不是伪装成正常结束。
            failure = Some(ApiError::internal("engine loop ended before request completed"));
        }
        if let Some(error) = failure {
            _inflight.outcome.record_api_error(&error);
            let payload = serde_json::json!({
                "error": { "message": error.to_string(), "type": "internal_error" }
            });
            yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
        }
        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}

/// 流式 n>1：把 n 个候选事件流 fan-in 为单一 SSE 流（PSERV-106）。
///
/// 每个事件发出一个含 n 个 choice 的 chunk（仅事件来源 index 携带增量，
/// 其余为空占位）；全部候选到达终态后发出终止 chunk（n 个 finish_reason
/// + 聚合 usage）。任一候选失败 → error chunk 整体失败。
pub(super) fn stream_response_multi(
    ctx: StreamContext<'_>,
    streams: Vec<RequestEvents>,
    guards: Vec<RequestGuard>,
) -> Response {
    let StreamContext {
        state,
        kind,
        id_prefix,
        model,
        prompt_tokens,
        k,
        inflight,
    } = ctx;
    let id = state.next_id(id_prefix);
    let created = unix_timestamp();
    let model = model.to_string();
    let n = streams.len();
    let tokenizer = state.tokenizer.clone();
    Sse::new(stream! {
        // 全部候选的 guard 随聚合流持有：流结束/drop 时统一取消。
        let _guards = guards;
        let _inflight = inflight;
        // 直接拉取：没有第二级 mailbox 或需要独立回收的转发任务。
        let mut merged = SelectAll::new();
        for (i, mut events) in streams.into_iter().enumerate() {
            merged.push(Box::pin(stream! {
                while let Some(event) = events.recv().await {
                    yield (i, event);
                }
            }));
        }

        let mut failure: Option<ApiError> = None;
        let mut terminated = false;
        let mut remaining = n;
        let mut finish_reasons: Vec<Option<String>> = vec![None; n];
        let mut completion_tokens: Vec<usize> = vec![0; n];
        // 每个候选各自的已发送字节偏移；多候选流的 chunk 交错到达。
        let mut emitted_offsets: Vec<usize> = vec![0; n];

        while let Some((i, event)) = merged.next().await {
            match event {
                RequestEvent::Chunk(chunk, logprobs) => {
                    let chunk_len = chunk.len();
                    let lp_out = logprobs.as_ref().map(|lp| {
                        logprobs_output_at(
                            std::slice::from_ref(lp),
                            tokenizer.as_ref(),
                            k,
                            emitted_offsets[i],
                        )
                    });
                    let meta = SseMeta {
                        id: &id,
                        created,
                        model: &model,
                    };
                    let payload =
                        kind.multi_chunk_payload(&meta, n, i, &chunk, lp_out.as_ref());
                    yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    emitted_offsets[i] += chunk_len;
                }
                RequestEvent::Done(completed) => {
                    remaining -= 1;
                    if completed.success {
                        finish_reasons[i] = Some(
                            completed
                                .finish_reason
                                .unwrap_or(FinishReason::Stop)
                                .as_str()
                                .to_string(),
                        );
                        completion_tokens[i] = completed.output_tokens.len();
                    } else {
                        failure = Some(completed_error(completed));
                        break;
                    }
                    if remaining == 0 {
                        terminated = true;
                        let completion_total: usize = completion_tokens.iter().sum();
                        let usage = Usage {
                            prompt_tokens,
                            completion_tokens: completion_total,
                            total_tokens: prompt_tokens + completion_total,
                        };
                        let reasons: Vec<&str> = finish_reasons
                            .iter()
                            .map(|r| r.as_deref().unwrap_or("stop"))
                            .collect();
                        let payload = kind.multi_final_payload(&id, created, &model, &reasons, &usage);
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                        break;
                    }
                }
            }
        }
        // error 已确定时立即取消其余候选，不等客户端继续读取 error/[DONE]。
        drop(_guards);
        drop(merged);
        if !terminated && failure.is_none() {
            // 通道关闭但未收到全部终态：明确报错而非伪装成正常结束
            failure = Some(ApiError::internal("engine loop ended before all candidates completed"));
        }
        if let Some(error) = failure {
            _inflight.outcome.record_api_error(&error);
            let payload = serde_json::json!({
                "error": { "message": error.to_string(), "type": "internal_error" }
            });
            yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
        }
        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}
