use crate::error::EngineError;
use crate::tokenizer::TokenizerTrait;
use crate::types::{
    CancellationReason, CompletedRequest, FinishReason, GenerationParams, TokenLogprobs,
};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

/// 将终态请求转换为 API 结果；失败的请求映射为 500 错误。
pub(super) fn generation_result(
    prompt_tokens: usize,
    completed: CompletedRequest,
) -> Result<GenerationResult, ApiError> {
    if completed.success {
        Ok(GenerationResult {
            text: completed.output_text,
            prompt_tokens,
            completion_tokens: completed.output_tokens.len(),
            finish_reason: completed
                .finish_reason
                .unwrap_or(FinishReason::Stop)
                .as_str()
                .to_string(),
            logprobs: completed.logprobs,
        })
    } else {
        Err(completed_error(completed))
    }
}

pub(super) fn completed_error(completed: CompletedRequest) -> ApiError {
    match completed.cancellation {
        Some(reason) => ApiError::Cancelled(reason),
        None => ApiError::internal(
            completed
                .error
                .unwrap_or_else(|| "generation failed".into()),
        ),
    }
}

/// HTTP API 错误，输出 OpenAI 风格的错误信封。
///
/// 将引擎分层错误映射到恰当的状态码：
/// 验证错误 → 400，过载（内存压力 / 并发上限）→ 429（含 `Retry-After`），
/// 资源不存在 → 404，其余内部错误 → 500。
#[derive(Debug, thiserror::Error)]
pub(super) enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Overloaded(String),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    Cancelled(CancellationReason),
}

impl ApiError {
    pub(super) fn internal(message: impl Into<String>) -> Self {
        ApiError::Internal(message.into())
    }
}

impl From<EngineError> for ApiError {
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::EmptyInput
            | EngineError::InputTooLong(_, _)
            | EngineError::TotalLengthTooLong(_, _)
            | EngineError::InvalidMaxTokens(_)
            | EngineError::InvalidTemperature(_)
            | EngineError::InvalidTopP(_)
            | EngineError::TooManyStopSequences(_)
            | EngineError::UnsupportedGenerationMode(_) => ApiError::BadRequest(err.to_string()),
            EngineError::MemoryPressure | EngineError::MaxConcurrentSequencesReached(_) => {
                ApiError::Overloaded(err.to_string())
            }
            EngineError::ShuttingDown => ApiError::Cancelled(CancellationReason::ServerShutdown),
            _ => ApiError::Internal(err.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, error_type, message) = match self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, "invalid_request_error", m),
            ApiError::NotFound(m) => (StatusCode::NOT_FOUND, "invalid_request_error", m),
            ApiError::Overloaded(m) => (StatusCode::TOO_MANY_REQUESTS, "overloaded_error", m),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error", m),
            ApiError::Cancelled(reason) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                reason.to_string(),
            ),
        };
        let mut response = Json(serde_json::json!({
            "error": { "message": message, "type": error_type }
        }))
        .into_response();
        *response.status_mut() = status;
        if status == StatusCode::TOO_MANY_REQUESTS {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        response
    }
}

/// 服务层内部的生成结果（HTTP 层私有类型，不属于库公共 API）。
#[derive(Debug)]
pub(super) struct GenerationResult {
    /// 生成的文本
    pub(super) text: String,
    /// prompt token 数
    pub(super) prompt_tokens: usize,
    /// 生成 token 数
    pub(super) completion_tokens: usize,
    /// 生成结束原因（stop / length）
    pub(super) finish_reason: String,
    /// 每个生成 token 的 logprob（请求启用时）
    pub(super) logprobs: Option<Vec<TokenLogprobs>>,
}

/// `stop` 停止序列：单个字符串或字符串数组（OpenAI 兼容形态）。
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequence {
    /// 是否等价于"不停止"（null / 空字符串 / 空数组）。
    fn is_empty(&self) -> bool {
        match self {
            StopSequence::Single(s) => s.is_empty(),
            StopSequence::Multiple(v) => v.is_empty(),
        }
    }

    /// 展开为字符串列表（PSERV-105：stop 已支持，交给引擎生成端检测）。
    fn to_vec(&self) -> Vec<String> {
        match self {
            StopSequence::Single(s) => vec![s.clone()],
            StopSequence::Multiple(v) => v.clone(),
        }
    }
}

/// 将请求的 `stop` 字段展开为引擎使用的停止序列列表。
/// 空序列（null / 空字符串 / 空数组）等价于未提供。
pub(super) fn stop_sequences(stop: Option<StopSequence>) -> Vec<String> {
    match stop {
        Some(s) if s.is_empty() => Vec::new(),
        Some(s) => s.to_vec(),
        None => Vec::new(),
    }
}

/// OpenAI `logprobs` 参数：bool 或 int（新版允许 int 指定 top 候选数）。
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum LogprobsParam {
    Bool(bool),
    Count(u64),
}

/// 解析 `logprobs` 为引擎参数：`None` 表示不返回；
/// `Some(k)` 表示返回每个 token 的 logprob 及前 k 个候选（`1..=5`）。
pub(super) fn logprobs_param(p: Option<LogprobsParam>) -> Result<Option<usize>, ApiError> {
    match p {
        None => Ok(None),
        Some(LogprobsParam::Bool(false)) => Ok(None),
        Some(LogprobsParam::Bool(true)) => Ok(Some(1)),
        Some(LogprobsParam::Count(0)) => Ok(None),
        Some(LogprobsParam::Count(k)) if k <= 5 => Ok(Some(k as usize)),
        Some(LogprobsParam::Count(k)) => Err(ApiError::BadRequest(format!(
            "logprobs must be between 0 and 5, got {k}"
        ))),
    }
}

/// CPU 后端未实现的 OpenAI 兼容参数（PSERV-104）。
///
/// 与 PSERV-101 的原则一致：不支持的参数在准入阶段显式拒绝（400），
/// 而不是被 serde 静默忽略。仅"非默认值"被拒绝——默认值（例如
/// `frequency_penalty=0`、`n=1`、`stop=null`/`[]`、`echo=false`）语义上
/// 无害，直接放行。其余完全未知的字段（如 `user`）仍被忽略，不影响
/// 生成语义。
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(super) struct UnsupportedParams {
    seed: Option<i64>,
    echo: Option<bool>,
    suffix: Option<String>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    best_of: Option<u32>,
    stream_options: Option<serde_json::Value>,
    // chat/completions 特有
    tools: Option<serde_json::Value>,
    tool_choice: Option<serde_json::Value>,
    response_format: Option<serde_json::Value>,
    function_call: Option<serde_json::Value>,
    functions: Option<serde_json::Value>,
}

/// 值是否为空数组（等价于"未提供"）。
fn is_empty_array(v: &serde_json::Value) -> bool {
    matches!(v, serde_json::Value::Array(a) if a.is_empty())
}

/// 拒绝未支持参数的非默认值（PSERV-104）。
///
/// 返回 400 + `invalid_request_error`，消息带参数名以便客户端定位。
pub(super) fn reject_unsupported_params(p: &UnsupportedParams) -> Result<(), ApiError> {
    let unsupported = |name: &str| {
        Err(ApiError::BadRequest(format!(
            "parameter '{name}' is not supported by the CPU reference backend"
        )))
    };

    if p.seed.is_some() {
        return unsupported("seed");
    }
    if p.echo == Some(true) {
        return unsupported("echo");
    }
    if p.suffix.as_ref().is_some_and(|s| !s.is_empty()) {
        return unsupported("suffix");
    }
    // NaN 会绕过 `!= 0.0` 的「未启用」判断而被误当成 unsupported，这里先显式拒绝，
    // 给出明确的非法参数错误而非误导性的「不支持」。
    if p.frequency_penalty.is_some_and(|v| !v.is_finite()) {
        return Err(ApiError::BadRequest(
            "frequency_penalty must be a finite number".to_string(),
        ));
    }
    if p.presence_penalty.is_some_and(|v| !v.is_finite()) {
        return Err(ApiError::BadRequest(
            "presence_penalty must be a finite number".to_string(),
        ));
    }
    if p.frequency_penalty.is_some_and(|v| v != 0.0) {
        return unsupported("frequency_penalty");
    }
    if p.presence_penalty.is_some_and(|v| v != 0.0) {
        return unsupported("presence_penalty");
    }
    if p.best_of.is_some_and(|v| v != 1) {
        return unsupported("best_of");
    }
    if p.stream_options.is_some() {
        return unsupported("stream_options");
    }
    if p.tools.as_ref().is_some_and(|v| !is_empty_array(v)) {
        return unsupported("tools");
    }
    if p.tool_choice.is_some() {
        return unsupported("tool_choice");
    }
    if p.response_format.is_some() {
        return unsupported("response_format");
    }
    if p.function_call.is_some() {
        return unsupported("function_call");
    }
    if p.functions.as_ref().is_some_and(|v| !is_empty_array(v)) {
        return unsupported("functions");
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
pub(super) struct CompletionRequest {
    pub(super) model: Option<String>,
    pub(super) prompt: String,
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) stream: Option<bool>,
    pub(super) stop: Option<StopSequence>,
    pub(super) n: Option<u32>,
    pub(super) logprobs: Option<LogprobsParam>,
    /// 调度优先级（PSERV-112）：数值越大越先调度，缺省 0。
    pub(super) priority: Option<u8>,
    #[serde(flatten)]
    pub(super) unsupported: UnsupportedParams,
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionRequest {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) stream: Option<bool>,
    pub(super) stop: Option<StopSequence>,
    pub(super) n: Option<u32>,
    pub(super) logprobs: Option<LogprobsParam>,
    /// 调度优先级（PSERV-112）：数值越大越先调度，缺省 0。
    pub(super) priority: Option<u8>,
    #[serde(flatten)]
    pub(super) unsupported: UnsupportedParams,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub(super) struct ChatMessage {
    pub(super) role: String,
    pub(super) content: String,
}

#[derive(Serialize)]
pub(super) struct CompletionResponse {
    pub(super) id: String,
    pub(super) object: &'static str,
    pub(super) created: u64,
    pub(super) model: String,
    pub(super) choices: Vec<CompletionChoice>,
    pub(super) usage: Usage,
}

#[derive(Serialize)]
pub(super) struct CompletionChoice {
    pub(super) text: String,
    pub(super) index: u32,
    pub(super) finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) logprobs: Option<LogprobsOutput>,
}

#[derive(Serialize)]
pub(super) struct ChatCompletionResponse {
    pub(super) id: String,
    pub(super) object: &'static str,
    pub(super) created: u64,
    pub(super) model: String,
    pub(super) choices: Vec<ChatCompletionChoice>,
    pub(super) usage: Usage,
}

#[derive(Serialize)]
pub(super) struct ChatCompletionChoice {
    pub(super) index: u32,
    pub(super) message: ChatMessage,
    pub(super) finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) logprobs: Option<LogprobsOutput>,
}

/// OpenAI `logprobs` 响应块（每个 choice 一个）。
#[derive(Serialize)]
pub(super) struct LogprobsOutput {
    /// 每个生成 token 的文本表示
    pub(super) tokens: Vec<String>,
    /// 每个生成 token 的对数概率
    pub(super) token_logprobs: Vec<f32>,
    /// 每位置前 k 个候选（token 文本 → logprob）
    pub(super) top_logprobs: Vec<serde_json::Map<String, serde_json::Value>>,
    /// 每 token 在输出文本中的起始字节偏移
    /// 与引擎的 stop 截断一样按 UTF-8 字节累计。
    pub(super) text_offset: Vec<usize>,
}

/// 从引擎返回的 logprob 信息构造 OpenAI logprobs 响应块。
///
/// `k` 为请求指定的 top 候选数；token 文本用服务层持有的 tokenizer 解码，
/// 特殊 token（解码为空）以 `<token_id=N>` 占位。
pub(super) fn logprobs_output(
    logprobs: &[TokenLogprobs],
    tokenizer: &dyn TokenizerTrait,
    k: usize,
) -> LogprobsOutput {
    // 单独 decode 一个 token 会丢掉词间空格，也可能把半个字符变成替换符。
    let mut decoder = tokenizer.create_decoder();
    let mut offset = 0;
    let positions = logprobs.iter().map(|lp| {
        let start = offset;
        if let Ok(Some(text)) = decoder.push(lp.token) {
            offset += text.len();
        }
        (start, lp)
    });
    format_logprobs(positions, tokenizer, k)
}

/// 流式输出直接使用合并片段时记录的位置，按候选独立累计。
pub(super) fn logprobs_output_at(
    logprobs: &[(usize, TokenLogprobs)],
    tokenizer: &dyn TokenizerTrait,
    k: usize,
    base_offset: usize,
) -> LogprobsOutput {
    let positions = logprobs
        .iter()
        .map(|(offset, lp)| (base_offset + offset, lp));
    format_logprobs(positions, tokenizer, k)
}

fn format_logprobs<'a>(
    logprobs: impl ExactSizeIterator<Item = (usize, &'a TokenLogprobs)>,
    tokenizer: &dyn TokenizerTrait,
    k: usize,
) -> LogprobsOutput {
    let mut tokens = Vec::with_capacity(logprobs.len());
    let mut token_logprobs = Vec::with_capacity(logprobs.len());
    let mut top_logprobs = Vec::with_capacity(logprobs.len());
    let mut text_offset = Vec::with_capacity(logprobs.len());

    for (offset, lp) in logprobs {
        let token_text = tokenizer.try_decode(&[lp.token]).unwrap_or_default();
        let token_label = if token_text.is_empty() {
            format!("<token_id={}>", lp.token)
        } else {
            token_text
        };
        tokens.push(token_label);
        token_logprobs.push(lp.logprob);
        text_offset.push(offset);

        let top = lp
            .top_logprobs
            .iter()
            .take(k)
            .map(|(id, logprob)| {
                let text = tokenizer.try_decode(&[*id]).unwrap_or_default();
                let label = if text.is_empty() {
                    format!("<token_id={id}>")
                } else {
                    text
                };
                (label, serde_json::json!(logprob))
            })
            .collect();
        top_logprobs.push(top);
    }

    LogprobsOutput {
        tokens,
        token_logprobs,
        top_logprobs,
        text_offset,
    }
}

#[derive(Serialize)]
pub(super) struct Usage {
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) total_tokens: usize,
}

pub(super) struct PreparedGenerationRequest {
    pub(super) model: String,
    pub(super) prompt: String,
    pub(super) params: GenerationParams,
    pub(super) stream: bool,
    /// 候选数（OpenAI `n`）：同一 prompt 生成 n 个独立候选。
    pub(super) n: usize,
}
