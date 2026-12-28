//! 推理引擎 - 主编排器
//!
//! 协调所有组件实现端到端推理：
//! - Tokenizer 用于文本处理
//! - Scheduler 用于请求管理
//! - GPU Executor 用于计算
//! - KV Cache Manager 用于内存管理
//!
//! # 架构
//!
//! ```text
//! ┌─────────────────────────────────────────┐
//! │            InferenceEngine              │
//! │  ┌──────────┐  ┌──────────┐  ┌───────┐  │
//! │  │Tokenizer │  │Scheduler │  │  GPU  │  │
//! │  │          │  │          │  │Executor│ │
//! │  └──────────┘  └────┬─────┘  └───────┘  │
//! │                     │                    │
//! │              ┌──────▼──────┐            │
//! │              │ KV Cache    │            │
//! │              │ Manager     │            │
//! │              └─────────────┘            │
//! └─────────────────────────────────────────┘
//! ```
//!
//! # 示例
//!
//! ```rust
//! use paged_serving::{EngineConfig, GenerationParams, InferenceEngine};
//!
//! // 创建引擎
//! let config = EngineConfig::default();
//! let mut engine = InferenceEngine::new(config)?;
//!
//! // 提交请求（CPU 参考后端当前仅支持 greedy：temperature = 0.0, top_p = 1.0）
//! let params = GenerationParams {
//!     max_tokens: 50,
//!     ..GenerationParams::default()
//! };
//! let (request_id, _prompt_tokens) = engine.submit_request("你好，世界！", params)?;
//!
//! // 运行推理
//! let completed = engine.run();
//!
//! for result in completed {
//!     println!("输出: {}", result.output_text);
//! }
//! # Ok::<(), paged_serving::EngineError>(())
//! ```

use crate::config::EngineConfig;
use crate::error::EngineError;
use crate::execution_pipeline::BatchExecutionPipeline;
use crate::gpu_executor::{create_default_gpu_executor, GPUExecutorTrait};
use crate::scheduler::Scheduler;
use crate::tokenizer::{build_tokenizer, IncrementalDecoder, TokenizerTrait};
use crate::types::{
    CompletedRequest, FinishReason, GenerationParams, Request, RequestId, RequestState, SeqId,
    TokenId, TokenLogprobs,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// 本步为单个请求生成的文本片段：`(request_id, 解码文本, 该 token 的 logprob)`。
pub type StepChunk = (RequestId, String, Option<TokenLogprobs>);

/// 文本中第一个 stop 序列出现的**字节偏移**（`str::find` 语义，取最早命中者）。
fn find_stop_sequence(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// 输出 token 中位于字节偏移 `byte_offset` 之前（不含）的 token 数。
///
/// `str::find` 返回的是**字节偏移**（而非字符偏移），因此这里必须按
/// 每个 token 解码后的**字节长度**（`str::len`）累加，才能与非 ASCII
/// 文本精确对齐。对逐字符 tokenizer（SimpleTokenizer）两者等价；对
/// 子词 tokenizer（HuggingFace）保守下取整——stop 序列开头的部分
/// token 也会一并移除，保证输出中绝不残留 stop 序列。
fn tokens_before_char(
    tokens: &[TokenId],
    tokenizer: &dyn TokenizerTrait,
    byte_offset: usize,
) -> usize {
    let mut len = 0usize;
    for (i, &token) in tokens.iter().enumerate() {
        if len >= byte_offset {
            return i;
        }
        if let Ok(segment) = tokenizer.try_decode(&[token]) {
            len += segment.len();
            // stop 起点落在本 token 解码文本内部：token 不可分割，整枚移除，
            // 否则 stop 序列会随该 token 残留到输出中（2026-12-26 修复）。
            if len > byte_offset {
                return i;
            }
        }
    }
    tokens.len()
}

/// 单请求输出流状态：统一增量解码与 stop 序列检测（单一 IncrementalDecoder）。
///
/// - 无 stop 序列时零滞留，逐 token 直接透传解码片段；
/// - 配置了 stop 序列时，维持 `max_stop_len - 1` 字节的尾部滞留窗口（对齐 UTF-8 字符边界），
///   避免跨 token stop 前缀提前泄漏到流式 SSE；命中 stop 时只冲刷截断前的安全前缀，
///   正常结束时由 `finish()` 冲刷 decoder 与滞留缓冲。
struct OutputStreamState {
    decoder: Box<dyn IncrementalDecoder>,
    stops: Vec<String>,
    max_stop_len: usize,
    /// 仅在 `max_stop_len > 0` 时累积已解码文本，避免无 stop 请求额外拷贝。
    text: String,
    emitted: usize,
    scanned: usize,
}

enum StreamPush {
    /// 正常推进，携带本步可安全推送给客户端的文本（可能为空）。
    Emit(Option<String>),
    /// 命中 stop 序列，返回 stop 起点在 `text` 中的字节偏移。
    StopAt(usize),
}

impl OutputStreamState {
    fn new(decoder: Box<dyn IncrementalDecoder>, raw_stops: &[String]) -> Self {
        let stops: Vec<String> = raw_stops
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            decoder,
            stops,
            max_stop_len,
            text: String::new(),
            emitted: 0,
            scanned: 0,
        }
    }

    fn has_stops(&self) -> bool {
        self.max_stop_len > 0
    }

    /// 搜索新增文本中最早出现的 stop 起点（全局字节偏移），回退窗口 `max_stop_len - 1`。
    fn scan_stop(&mut self) -> Option<usize> {
        let mut from = self
            .scanned
            .saturating_sub(self.max_stop_len.saturating_sub(1));
        from = from.min(self.text.len());
        while from > 0 && !self.text.is_char_boundary(from) {
            from -= 1;
        }
        if let Some(offset) = find_stop_sequence(&self.text[from..], &self.stops) {
            Some(from + offset)
        } else {
            self.scanned = self.text.len();
            None
        }
    }

    fn push(&mut self, token: TokenId) -> Result<StreamPush, String> {
        let piece = self.decoder.push(token)?;
        if !self.has_stops() {
            return Ok(StreamPush::Emit(piece.filter(|s| !s.is_empty())));
        }
        if let Some(p) = piece {
            self.text.push_str(&p);
        }
        if let Some(start) = self.scan_stop() {
            return Ok(StreamPush::StopAt(start));
        }
        let holdback = self.max_stop_len.saturating_sub(1);
        let mut safe_end = self.text.len().saturating_sub(holdback);
        while safe_end > self.emitted && !self.text.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end > self.emitted {
            let chunk = self.text[self.emitted..safe_end].to_string();
            self.emitted = safe_end;
            Ok(StreamPush::Emit(Some(chunk)))
        } else {
            Ok(StreamPush::Emit(None))
        }
    }

    /// 命中 stop 并确定保留字节前缀上限 `kept_len` 后，冲刷尚未发出的安全前缀。
    fn take_prefix_up_to(&mut self, kept_len: usize) -> Option<String> {
        let mut end = kept_len.min(self.text.len());
        while end > self.emitted && !self.text.is_char_boundary(end) {
            end -= 1;
        }
        if end > self.emitted {
            let chunk = self.text[self.emitted..end].to_string();
            self.emitted = end;
            Some(chunk)
        } else {
            None
        }
    }

    /// 正常终态收尾：冲刷 decoder 内部残余及滞留缓冲。
    /// 若滞留末尾冲刷后触发了 stop，返回 `StopAt(start)` 由调用方截断。
    fn finish(&mut self) -> Result<StreamPush, String> {
        let tail = self.decoder.finish()?;
        if !self.has_stops() {
            return Ok(StreamPush::Emit(tail.filter(|s| !s.is_empty())));
        }
        if let Some(t) = tail {
            self.text.push_str(&t);
        }
        if let Some(start) = self.scan_stop() {
            return Ok(StreamPush::StopAt(start));
        }
        if self.emitted < self.text.len() {
            let chunk = self.text[self.emitted..].to_string();
            self.emitted = self.text.len();
            Ok(StreamPush::Emit(Some(chunk)))
        } else {
            Ok(StreamPush::Emit(None))
        }
    }
}

/// 推理引擎
///
/// 主编排器，协调所有组件实现端到端推理。
///
/// # 组件
///
/// - **Tokenizer** - 文本与 token 之间的转换
/// - **Scheduler** - 请求调度和批次管理
/// - **GPU Executor** - GPU 计算执行
/// - **KV Cache Manager** - KV Cache 内存管理
///
/// # 示例
///
/// ```rust
/// use paged_serving::{EngineConfig, InferenceEngine};
///
/// let config = EngineConfig::default();
/// let engine = InferenceEngine::new(config)?;
/// # Ok::<(), paged_serving::EngineError>(())
/// ```
pub struct InferenceEngine {
    config: EngineConfig,
    tokenizer: Arc<dyn TokenizerTrait>,
    scheduler: Scheduler,
    execution_pipeline: BatchExecutionPipeline,
    /// 每请求输出流状态（单一增量解码器 + stop 尾部滞留检测），生命周期与请求一致。
    output_streams: HashMap<RequestId, OutputStreamState>,
    eos_token_id: u32,
    total_requests: u64,
    completed_requests_count: u64,
    failed_requests_count: u64,
    cancelled_requests_count: u64,
    total_tokens_generated: u64,
    next_request_id: RequestId,
}

impl InferenceEngine {
    /// 创建新的推理引擎（使用默认组件）
    ///
    /// # 参数
    ///
    /// * `config` - 引擎配置
    ///
    /// # 错误
    ///
    /// 如果配置无效，返回 [`EngineError::Config`]。
    ///
    /// # 示例
    ///
    /// ```rust
    /// use paged_serving::{EngineConfig, InferenceEngine};
    ///
    /// let config = EngineConfig::default();
    /// let engine = InferenceEngine::new(config)?;
    /// # Ok::<(), paged_serving::EngineError>(())
    /// ```
    pub fn new(config: EngineConfig) -> Result<Self, EngineError> {
        config.validate()?;

        let tokenizer: Arc<dyn TokenizerTrait> = Arc::from(build_tokenizer(&config)?);
        let vocab_size = tokenizer.vocab_size();
        let eos_token_id = tokenizer.eos_token_id();

        let gpu_executor = create_default_gpu_executor(config.clone(), vocab_size)?;
        let mut scheduler = Scheduler::new(config.clone());
        // 调度上限与后端真实批量能力对账：调度器不发出后端跑不动的 batch。
        scheduler.reconcile_backend_batch_cap(gpu_executor.capabilities().max_batch_seqs);
        let execution_pipeline = BatchExecutionPipeline::new(gpu_executor, &config);

        Ok(Self {
            config,
            tokenizer,
            scheduler,
            execution_pipeline,
            output_streams: HashMap::new(),
            eos_token_id,
            total_requests: 0,
            completed_requests_count: 0,
            failed_requests_count: 0,
            cancelled_requests_count: 0,
            total_tokens_generated: 0,
            next_request_id: 1,
        })
    }

    /// 使用自定义组件创建引擎（用于测试）
    ///
    /// # 参数
    ///
    /// * `config` - 引擎配置
    /// * `tokenizer` - 自定义分词器
    /// * `scheduler` - 自定义调度器
    /// * `gpu_executor` - 自定义 GPU 执行器
    pub fn with_components(
        config: EngineConfig,
        tokenizer: Box<dyn TokenizerTrait>,
        scheduler: Scheduler,
        gpu_executor: Box<dyn GPUExecutorTrait>,
    ) -> Result<Self, EngineError> {
        config.validate()?;

        let tokenizer: Arc<dyn TokenizerTrait> = Arc::from(tokenizer);
        let eos_token_id = tokenizer.eos_token_id();
        let backend_cap = gpu_executor.capabilities().max_batch_seqs;
        let execution_pipeline = BatchExecutionPipeline::new(gpu_executor, &config);
        let mut scheduler = scheduler;
        scheduler.reconcile_backend_batch_cap(backend_cap);

        Ok(Self {
            config,
            tokenizer,
            scheduler,
            execution_pipeline,
            output_streams: HashMap::new(),
            eos_token_id,
            total_requests: 0,
            completed_requests_count: 0,
            failed_requests_count: 0,
            cancelled_requests_count: 0,
            total_tokens_generated: 0,
            next_request_id: 1,
        })
    }

    /// 提交新的推理请求
    ///
    /// # 参数
    ///
    /// * `text` - 输入文本
    /// * `params` - 生成参数
    ///
    /// # 返回
    ///
    /// `(请求唯一标识符, prompt token 数)`。prompt token 数来自提交时的
    /// 同一次分词，供服务层报告精确 usage，无需二次分词。
    ///
    /// # 错误
    ///
    /// - [`EngineError::EmptyInput`] / [`EngineError::InputTooLong`] / [`EngineError::TotalLengthTooLong`] - 参数无效或输入为空
    /// - [`EngineError::MemoryPressure`] / [`EngineError::MaxConcurrentSequencesReached`] - 内存压力或达到序列上限
    ///
    /// # 示例
    ///
    /// ```rust
    /// use paged_serving::{EngineConfig, GenerationParams, InferenceEngine};
    ///
    /// let config = EngineConfig::default();
    /// let mut engine = InferenceEngine::new(config)?;
    ///
    /// let params = GenerationParams {
    ///     max_tokens: 50,
    ///     ..GenerationParams::default()
    /// };
    ///
    /// let (request_id, prompt_tokens) = engine.submit_request("你好", params)?;
    /// assert!(request_id > 0 && prompt_tokens > 0);
    /// # Ok::<(), paged_serving::EngineError>(())
    /// ```
    pub fn submit_request(
        &mut self,
        text: &str,
        params: GenerationParams,
    ) -> Result<(RequestId, usize), EngineError> {
        // 验证参数
        params.validate()?;

        // 后端能力校验：不支持的采样语义在 submit 阶段诚实失败，
        // 而不是在执行时被后端静默降级为 greedy。
        if !self.execution_pipeline.capabilities().sampling && !params.is_greedy() {
            return Err(EngineError::UnsupportedGenerationMode(format!(
                "backend only supports greedy decoding (temperature == 0.0, top_p == 1.0), \
                 got temperature = {}, top_p = {}",
                params.temperature, params.top_p
            )));
        }
        // logprobs 同理：后端不支持时显式拒绝，不让响应静默缺字段。
        if !self.execution_pipeline.capabilities().logprobs && params.logprobs.is_some() {
            return Err(EngineError::UnsupportedGenerationMode(
                "backend does not produce logprobs".into(),
            ));
        }

        // 验证输入
        if text.is_empty() {
            return Err(EngineError::EmptyInput);
        }

        // 分词
        let input_tokens = self
            .tokenizer
            .try_encode(text)
            .map_err(EngineError::Tokenization)?;
        let prompt_tokens = input_tokens.len();

        // 检查 prompt 长度
        if input_tokens.len() > self.config.max_model_len as usize {
            return Err(EngineError::InputTooLong(
                input_tokens.len(),
                self.config.max_model_len,
            ));
        }

        let total_requested_tokens = input_tokens.len() + params.max_tokens as usize;
        if total_requested_tokens > self.config.max_model_len as usize {
            return Err(EngineError::TotalLengthTooLong(
                total_requested_tokens,
                self.config.max_model_len,
            ));
        }

        // 创建请求（使用实例级 ID）
        let request_id = self.next_request_id;
        let output_stream = OutputStreamState::new(self.tokenizer.create_decoder(), &params.stop);
        let request = Request::new(request_id, input_tokens, params);

        // 添加到调度器；成功后才推进 request_id，避免 add_request 失败
        // （如 MemoryPressure）时产生 id 空洞、metrics 与外层 request_id 不连续。
        self.scheduler.add_request(request)?;
        self.next_request_id += 1;
        self.total_requests += 1;
        self.output_streams.insert(request_id, output_stream);

        Ok((request_id, prompt_tokens))
    }

    /// 执行一步推理
    ///
    /// 调度下一批次并通过执行流水线完成 GPU 计算。
    ///
    /// # 返回
    ///
    /// 本次步骤完成的请求列表。
    pub fn step(&mut self) -> Result<Vec<CompletedRequest>, EngineError> {
        self.step_events().map(|events| events.completed)
    }

    /// 执行一步推理，并返回细粒度事件
    ///
    /// 除完成请求外，还报告本步为每个请求新生成的 token（已解码为文本片段），
    /// 供服务层驱动 token 级流式响应。
    pub fn step_events(&mut self) -> Result<StepEvents, EngineError> {
        // 调度下一批次
        let scheduler_output = self.scheduler.schedule();
        let mut generated: Vec<(RequestId, TokenId)> = Vec::new();

        if !scheduler_output.is_empty() {
            // seq_id → request_id 映射，用于把生成的 token 归属到请求
            let request_id_by_seq: HashMap<SeqId, RequestId> = scheduler_output
                .prefill_sequences
                .iter()
                .map(|seq| (seq.seq_id, seq.request_id))
                .chain(
                    scheduler_output
                        .decode_sequences
                        .iter()
                        .map(|seq| (seq.seq_id, seq.request_id)),
                )
                .collect();
            let seq_ids = scheduler_output.seq_ids();

            // 通过批次执行流水线完成 GPU 计算（含重试）
            match self.execution_pipeline.execute(&scheduler_output) {
                Ok(execution_output) => {
                    // ABI v3：执行器只返回成功序列（seq_status==OK）。调度集合中
                    // 缺失的 seq_id 视为后端逐序列失败，单独标记失败而不株连。
                    let produced: HashSet<SeqId> =
                        execution_output.seq_ids.iter().copied().collect();
                    let failed: Vec<SeqId> = seq_ids
                        .iter()
                        .copied()
                        .filter(|s| !produced.contains(s))
                        .collect();
                    if !failed.is_empty() {
                        self.scheduler.fail_sequences(
                            failed,
                            "backend reported per-sequence failure (seq_status)",
                        );
                    }
                    for (seq_id, token) in execution_output
                        .seq_ids
                        .iter()
                        .zip(execution_output.next_tokens.iter())
                    {
                        if let Some(&request_id) = request_id_by_seq.get(seq_id) {
                            generated.push((request_id, *token));
                        }
                    }
                    self.scheduler
                        .update_sequences(&execution_output, self.eos_token_id);
                }
                Err(engine_error) => {
                    let reason = engine_error.to_string();
                    self.scheduler.fail_sequences(seq_ids, &reason);
                    // 失败路径同样排出终态并销毁对应 decoder（不回放缓冲文本）
                    let (completed, tail_chunks) = self.collect_completed_requests();
                    return if completed.is_empty() {
                        Err(engine_error)
                    } else {
                        Ok(StepEvents {
                            completed,
                            chunks: tail_chunks,
                        })
                    };
                }
            }
        }

        // 单一每请求输出流：同一次增量解码同时完成 stop 检测（含尾部滞留防泄漏）与流式切片产出。
        let mut chunks: Vec<StepChunk> = Vec::new();
        for (request_id, token) in generated {
            let Some(stream) = self.output_streams.get_mut(&request_id) else {
                continue;
            };
            // 该 token 的 logprob（update_sequences 已把 logprobs 累积到请求）
            let token_logprobs = self
                .scheduler
                .get_request_by_id(request_id)
                .filter(|r| r.params.logprobs.is_some())
                .and_then(|r| r.logprobs.last().cloned());
            match stream.push(token) {
                Ok(StreamPush::Emit(Some(text))) if !text.is_empty() => {
                    chunks.push((request_id, text, token_logprobs));
                }
                Ok(StreamPush::Emit(_)) => {}
                Ok(StreamPush::StopAt(start)) => {
                    let stop_trunc = self.scheduler.get_request_by_id(request_id).map(|req| {
                        let keep = tokens_before_char(&req.output_tokens, &*self.tokenizer, start);
                        let kept_len = self
                            .tokenizer
                            .try_decode(&req.output_tokens[..keep])
                            .map(|t| t.len())
                            .unwrap_or(start)
                            .min(start);
                        (keep, kept_len)
                    });
                    if let Some((keep, kept_len)) = stop_trunc {
                        if let Some(prefix) = stream.take_prefix_up_to(kept_len) {
                            chunks.push((request_id, prefix, None));
                        }
                        if self.scheduler.complete_by_stop_sequence(request_id, keep) {
                            self.output_streams.remove(&request_id);
                        }
                    }
                }
                Err(msg) => {
                    self.scheduler
                        .fail_by_request_id(request_id, &format!("tokenizer decode failed: {msg}"));
                    self.output_streams.remove(&request_id);
                }
            }
        }

        let (completed, tail_chunks) = self.collect_completed_requests();
        chunks.extend(tail_chunks);

        Ok(StepEvents { completed, chunks })
    }

    /// 排出所有到达终态的请求；同时销毁其输出流状态。
    ///
    /// 对成功完成的请求调用 `finish()` 冲刷 decoder 与 stop 滞留缓冲，作为本步附加片段返回
    /// （保证在 Done 事件之前送达）；失败/取消的请求直接丢弃状态。
    /// 到达终态的序列会先通知后端释放物理 KV 资源（[`GPUExecutorTrait::sequences_finished`]）。
    pub(crate) fn collect_completed_requests(&mut self) -> (Vec<CompletedRequest>, Vec<StepChunk>) {
        let completed_requests = self.scheduler.take_completed_with_seq_ids();
        if completed_requests.is_empty() {
            return (Vec::new(), Vec::new());
        }

        // 序列已释放逻辑 KV 块，通知后端同步释放其物理 KV 资源。
        let finished_seq_ids: Vec<SeqId> = completed_requests
            .iter()
            .map(|(seq_id, _)| *seq_id)
            .collect();
        self.execution_pipeline
            .sequences_finished(&finished_seq_ids);

        let mut tail_chunks: Vec<StepChunk> = Vec::new();
        let results = completed_requests
            .into_iter()
            .map(|(_, mut req)| {
                let mut stream = self.output_streams.remove(&req.id);
                // 正常完成且未在步进中命中 stop 时，先冲刷 decoder/滞留缓冲；
                // 若滞后解码器在 finish() 才吐出末尾 stop 序列，在此完成截断并标记 Stop。
                let mut pending_tail: Option<String> = None;
                if matches!(req.state, RequestState::Completed) && !req.stop_sequence_hit {
                    if let Some(ref mut s) = stream {
                        match s.finish() {
                            Ok(StreamPush::Emit(tail)) => {
                                pending_tail = tail.filter(|t| !t.is_empty());
                            }
                            Ok(StreamPush::StopAt(start)) => {
                                let keep =
                                    tokens_before_char(&req.output_tokens, &*self.tokenizer, start);
                                req.output_tokens.truncate(keep);
                                req.logprobs.truncate(keep);
                                req.stop_sequence_hit = true;
                                let kept_len = self
                                    .tokenizer
                                    .try_decode(&req.output_tokens)
                                    .map(|t| t.len())
                                    .unwrap_or(start)
                                    .min(start);
                                pending_tail = s.take_prefix_up_to(kept_len);
                            }
                            Err(msg) => {
                                log::warn!("decoder finish failed for request {}: {msg}", req.id);
                            }
                        }
                    }
                }

                let input_text = self.tokenizer.try_decode(&req.input_tokens).ok();
                let decoded_output = self.tokenizer.try_decode(&req.output_tokens);
                let tokenization_error = decoded_output.as_ref().err().cloned();
                let output_text = decoded_output.unwrap_or_default();
                let success =
                    matches!(req.state, RequestState::Completed) && tokenization_error.is_none();
                // 成功时区分停止原因：末 token 为 EOS → 自然停止；否则是达到
                // max_tokens 被截断。失败/取消的请求没有 finish_reason。
                let finish_reason = if success {
                    let stopped_on_eos = req.output_tokens.last() == Some(&self.eos_token_id);
                    // stop 序列命中（可能已把 EOS 之后的 token 截断）或 EOS → 自然停止
                    Some(if req.stop_sequence_hit || stopped_on_eos {
                        FinishReason::Stop
                    } else {
                        FinishReason::Length
                    })
                } else {
                    None
                };
                let error = match (&req.state, tokenization_error) {
                    (RequestState::Failed(msg), _) => Some(msg.clone()),
                    (RequestState::Cancelled(reason), _) => Some(reason.to_string()),
                    (_, Some(msg)) => Some(format!("tokenizer decode failed: {msg}")),
                    _ => None,
                };
                let cancellation = match req.state {
                    RequestState::Cancelled(reason) => Some(reason),
                    _ => None,
                };
                // logprobs：请求启用且后端实际提供了时才返回
                let logprobs = if req.params.logprobs.is_some() && !req.logprobs.is_empty() {
                    Some(req.logprobs.clone())
                } else {
                    None
                };

                if success {
                    if let Some(tail) = pending_tail {
                        // finish() 冲刷的末尾文本不对应单个新 token，logprobs 置空
                        tail_chunks.push((req.id, tail, None));
                    }
                }

                self.total_tokens_generated += req.output_tokens.len() as u64;
                if success {
                    self.completed_requests_count += 1;
                } else if cancellation.is_some() {
                    self.cancelled_requests_count += 1;
                } else {
                    self.failed_requests_count += 1;
                }

                CompletedRequest {
                    request_id: req.id,
                    input_text,
                    output_text,
                    output_tokens: req.output_tokens,
                    success,
                    error,
                    cancellation,
                    finish_reason,
                    logprobs,
                }
            })
            .collect();

        (results, tail_chunks)
    }

    /// 运行推理循环直到所有请求完成
    ///
    /// # 返回
    ///
    /// 所有完成的请求列表。
    ///
    /// # 示例
    ///
    /// ```rust
    /// use paged_serving::{EngineConfig, GenerationParams, InferenceEngine};
    ///
    /// let config = EngineConfig::default();
    /// let mut engine = InferenceEngine::new(config)?;
    ///
    /// let params = GenerationParams::default();
    /// engine.submit_request("测试", params)?;
    ///
    /// let completed = engine.run();
    /// for result in completed {
    ///     println!("输出: {}", result.output_text);
    /// }
    /// # Ok::<(), paged_serving::EngineError>(())
    /// ```
    pub fn run(&mut self) -> Vec<CompletedRequest> {
        // 先排出循环前已缓冲的终态（如 cancel_request 产生的失败请求）；
        // 非流式调用方不需要增量片段，丢弃 tail chunks（完整文本在 output_text）。
        let (mut all_completed, _) = self.collect_completed_requests();

        // 防死循环（B12）：pending 因 KV 预算/块不足而永远无法启动时，
        // has_pending_work() 恒真但每步空转（无序列执行、无完成排出、无在途序列）。
        // 连续 STALL_LIMIT 步无任何进展即判定卡死：记录错误并退出，而非无限自旋。
        const STALL_LIMIT: u32 = 100;
        let mut idle_steps: u32 = 0;

        while self.scheduler.has_pending_work() {
            let completed_before = all_completed.len();
            match self.step() {
                Ok(completed) => {
                    all_completed.extend(completed);
                }
                Err(e) => {
                    log::error!("推理步骤失败: {e}");
                }
            }
            let progressed = all_completed.len() != completed_before
                || self.scheduler.num_active_sequences() > 0;
            if progressed {
                idle_steps = 0;
            } else {
                idle_steps += 1;
                if idle_steps >= STALL_LIMIT {
                    log::error!(
                        "引擎连续 {STALL_LIMIT} 步无进展：pending 请求因 KV 预算/块不足 \
                         永远无法启动，将其标记失败后结束 run()（避免死循环）"
                    );
                    // 不遗留：把卡死的 pending 请求标记失败并排出，
                    // 调用方必须能拿到每个提交请求的终态。
                    self.scheduler
                        .fail_pending_requests("request 因 KV 预算/块不足永远无法启动");
                    break;
                }
            }
        }

        // 循环可能因 break 提前退出，补收一次终态（含 fail_pending_requests 排出的失败请求）。
        let (final_completed, _) = self.collect_completed_requests();
        all_completed.extend(final_completed);

        all_completed
    }

    /// 按 request_id 取消请求（客户端断连时由服务层调用）。
    ///
    /// 序列无论处于哪个阶段都会被标记取消并释放 KV 资源；
    /// 其终态会在下一步经常规完成通道排出。返回是否取消成功。
    pub fn cancel_request(&mut self, request_id: RequestId) -> bool {
        self.scheduler.cancel_by_request_id(request_id)
    }

    pub fn cancel_request_with_reason(
        &mut self,
        request_id: RequestId,
        reason: crate::types::CancellationReason,
    ) -> bool {
        self.scheduler
            .cancel_by_request_id_with_reason(request_id, reason)
    }

    pub(crate) fn fail_request(&mut self, request_id: RequestId, reason: &str) -> bool {
        self.scheduler.fail_by_request_id(request_id, reason)
    }

    /// 当前存活的每请求输出流数量（测试用：验证状态随终态清理）。
    #[cfg(test)]
    fn num_live_decoders(&self) -> usize {
        self.output_streams.len()
    }

    /// 检查是否有待处理的工作
    pub fn has_pending_work(&self) -> bool {
        self.scheduler.has_pending_work()
    }

    /// 把等待队列中的全部请求标记为失败（stall 兜底）。
    ///
    /// 连续空转（无完成、无活跃序列、pending 非空）意味着这些请求因
    /// KV 预算/块不足而永远无法启动；主动失败并排出，避免调用方
    /// （服务层 engine_loop / run()）无限忙等。返回被失败处理的请求数。
    pub fn fail_pending_requests(&mut self, reason: &str) -> usize {
        self.scheduler.fail_pending_requests(reason)
    }

    /// 获取内存利用率
    pub fn memory_utilization(&self) -> f32 {
        self.scheduler.get_memory_utilization()
    }

    /// 获取配置
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// 共享引擎持有的分词器句柄，供 HTTP 层解码 logprobs 等输出，
    /// 避免重复加载 `tokenizer.json` 或与注入的自定义分词器漂移。
    pub(crate) fn tokenizer(&self) -> Arc<dyn TokenizerTrait> {
        self.tokenizer.clone()
    }
}

/// 单步推理事件
///
/// 由 [`InferenceEngine::step_events`] 产生，供服务层驱动流式响应。
#[derive(Debug, Clone, Default)]
pub struct StepEvents {
    /// 本步到达终态（成功、失败或取消）的请求
    pub completed: Vec<CompletedRequest>,
    /// 本步为各请求新生成的文本片段（见 [`StepChunk`]）
    pub chunks: Vec<StepChunk>,
}

/// 引擎指标
///
/// 运行时统计信息。
#[derive(Debug, Clone, Default)]
pub struct EngineMetrics {
    /// 已提交请求总数
    pub total_requests: u64,
    /// 成功完成请求总数
    pub completed_requests: u64,
    /// 失败请求总数（不含主动取消）
    pub failed_requests: u64,
    /// 主动取消请求总数
    pub cancelled_requests: u64,
    /// 已生成 token 总数
    pub total_tokens_generated: u64,
    /// 当前内存利用率
    pub memory_utilization: f32,
    /// 当前活跃序列数
    pub active_sequences: u32,
}

impl InferenceEngine {
    /// 获取当前指标
    ///
    /// # 示例
    ///
    /// ```rust
    /// use paged_serving::{EngineConfig, InferenceEngine};
    ///
    /// let config = EngineConfig::default();
    /// let engine = InferenceEngine::new(config)?;
    ///
    /// let metrics = engine.get_metrics();
    /// println!("完成请求: {}", metrics.completed_requests);
    /// # Ok::<(), paged_serving::EngineError>(())
    /// ```
    pub fn get_metrics(&self) -> EngineMetrics {
        EngineMetrics {
            total_requests: self.total_requests,
            completed_requests: self.completed_requests_count,
            failed_requests: self.failed_requests_count,
            cancelled_requests: self.cancelled_requests_count,
            total_tokens_generated: self.total_tokens_generated,
            memory_utilization: self.memory_utilization(),
            active_sequences: self.scheduler.num_active_sequences() as u32,
        }
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
