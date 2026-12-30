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
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// 本步可交付的文本片段为 `(request_id, 解码文本, 该 token 的 logprob)`。
/// 组成同一字符的多个 token 或待判定停止词的片段可能在同一步交付。
/// 没有独立可见文本的 token 可携带空字符串和对应的 logprob。
pub type StepChunk = (RequestId, String, Option<TokenLogprobs>);

/// 文本中第一个 stop 序列出现的**字节偏移**（`str::find` 语义，取最早命中者）。
fn find_stop_sequence(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// 暂存可能跨 token 命中 stop 的完整片段。片段和累计 token 数一起排队，
/// 避免把子词或 UTF-8 字节分别解码后误算截断位置。
#[derive(Default)]
struct StreamBuffer {
    text: String,
    pending: VecDeque<(usize, StepChunk)>,
    emitted_tokens: usize,
    /// 已交付文本在完整输出文本中的字节偏移；stop 命中时与本次命中点
    /// 相加得到全文本字节偏移，供调用方按字节反推安全 token 数。
    emitted_bytes: usize,
}

impl StreamBuffer {
    fn push(
        &mut self,
        req: &Request,
        chunk: StepChunk,
        chunks: &mut Vec<StepChunk>,
    ) -> Option<usize> {
        let completed = matches!(req.state, RequestState::Completed);
        let has_text = !chunk.1.is_empty();
        if has_text || chunk.2.is_some() {
            self.text.push_str(&chunk.1);
            self.pending.push_back((req.output_tokens.len(), chunk));
        }
        if !has_text && !completed {
            return None;
        }
        let stops = &req.params.stop;
        let hit = find_stop_sequence(&self.text, stops);
        let safe = match hit {
            Some(start) => start,
            None if completed => self.text.len(),
            None => self.text.len() - self.possible_stop_prefix(stops),
        };

        // 一个片段可能覆盖多个字节甚至多个 token。只交付完整片段，
        // 使流式输出与截断后的 output_tokens、logprobs 使用同一边界。
        let mut sent = 0;
        let mut ready = 0;
        for (i, (_, chunk)) in self.pending.iter().enumerate() {
            if sent + chunk.1.len() > safe {
                break;
            }
            sent += chunk.1.len();
            // 空片段的概率和随后解出的字符同进同退。仅在正常终态单独交付尾部。
            if !chunk.1.is_empty() || (completed && hit.is_none()) {
                ready = i + 1;
            }
        }
        for (count, chunk) in self.pending.drain(..ready) {
            self.emitted_tokens = count;
            chunks.push(chunk);
        }
        self.text.drain(..sent);
        // 返回 stop 起点在完整输出文本中的字节偏移（drain 前的已交付字节
        // 与本次命中点相加；滞后解码器下 token 计数与文本边界会错位，
        // 截断必须按字节反推）。
        let stop_offset = hit.map(|start| start + self.emitted_bytes);
        self.emitted_bytes += sent;
        stop_offset
    }

    /// stop 终止后按保留 token 补交付：`keep` 为保留 token 数，`upto` 为
    /// 保留 token 文本的全局字节边界。产出时 token 序号不超过 `keep` 的
    /// 片段整块交付（带 logprob）；首个越界片段只按 `upto` 切出文本前缀
    /// （其 token 已被跨界移除，logprob 不再有意义）；其余片段丢弃。
    /// 保证流式文本拼接与 logprob 集合等于截断后的非流式结果。
    fn flush_to(&mut self, keep: usize, upto: usize, chunks: &mut Vec<StepChunk>) {
        while let Some((count, chunk)) = self.pending.pop_front() {
            if count <= keep {
                self.emitted_tokens = count;
                self.emitted_bytes += chunk.1.len();
                chunks.push(chunk);
                continue;
            }
            let prefix = upto.saturating_sub(self.emitted_bytes);
            if prefix > 0 && prefix < chunk.1.len() {
                let mut piece = chunk;
                piece.1 = piece.1[..prefix].to_string();
                piece.2 = None;
                chunks.push(piece);
                self.emitted_bytes = upto;
            }
            break;
        }
    }

    fn possible_stop_prefix(&self, stops: &[String]) -> usize {
        let text = self.text.as_bytes();
        let mut longest = 0;
        for stop in stops {
            let limit = text.len().min(stop.len().saturating_sub(1));
            for len in (longest + 1..=limit).rev() {
                if text.ends_with(&stop.as_bytes()[..len]) {
                    longest = len;
                    break;
                }
            }
        }
        longest
    }
}

/// stop 起点字节偏移对应的保留 token 数：取最大的 `n` 使
/// `try_decode(tokens[..n])` 的字节长度不超过 stop 起点前缀长度单调不减，
/// 单 token 解码在 byte-fallback/滞后解码器下会膨胀或丢失（替换符、空
/// 片段），只有完整前缀解码的字节长度才是权威文本坐标。stop 起点落在
/// 某个 token 的文本内部时，该 token 及之后的 token 整体移除。
fn tokens_before_byte_offset(
    tokens: &[TokenId],
    tokenizer: &dyn TokenizerTrait,
    byte_offset: usize,
) -> usize {
    let mut keep = 0usize;
    for n in 1..=tokens.len() {
        // 前缀解码长度非单调：byte-fallback 的部分字节先解成替换符（膨胀），
        // 字符补全后再收缩回真实长度，因此不能提前 break，全扫描取最大。
        if let Ok(text) = tokenizer.try_decode(&tokens[..n]) {
            if text.len() <= byte_offset {
                keep = n;
            }
        }
    }
    keep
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
    /// 每请求增量解码器：生命周期与请求一致（完成/取消/失败时销毁），
    /// 保证流式片段拼接 == 最终一次性 decode 文本。
    decoders: HashMap<RequestId, Box<dyn IncrementalDecoder>>,
    /// 只为启用 stop 或 logprobs 的请求暂存尚未确定能否输出的片段。
    stream_buffers: HashMap<RequestId, StreamBuffer>,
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
            decoders: HashMap::new(),
            stream_buffers: HashMap::new(),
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
            decoders: HashMap::new(),
            stream_buffers: HashMap::new(),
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

        // 分词器可能消去空白等输入，零长度 prefill 会导致整批形状校验失败。
        if prompt_tokens == 0 {
            return Err(EngineError::EmptyInput);
        }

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
        let request = Request::new(request_id, input_tokens, params);

        // 添加到调度器；成功后才推进 request_id，避免 add_request 失败
        // （如 MemoryPressure）时产生 id 空洞、metrics 与外层 request_id 不连续。
        self.scheduler.add_request(request)?;
        self.next_request_id += 1;
        self.total_requests += 1;
        self.decoders
            .insert(request_id, self.tokenizer.create_decoder());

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
        let mut generated = Vec::new();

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
                    self.scheduler
                        .update_sequences(&execution_output, self.eos_token_id);
                    let mut logprobs = execution_output.logprobs.into_iter();
                    for (seq_id, token) in execution_output
                        .seq_ids
                        .into_iter()
                        .zip(execution_output.next_tokens)
                    {
                        let lp = logprobs.next().flatten();
                        if let Some(&request_id) = request_id_by_seq.get(&seq_id) {
                            generated.push((request_id, token, lp));
                        }
                    }
                }
                Err(engine_error) => {
                    let reason = engine_error.to_string();
                    self.scheduler.fail_sequences(seq_ids, &reason);
                    // 失败路径同样排出终态并销毁对应 decoder（不回放缓冲文本）
                    let completed = self.collect_completed_requests();
                    return if completed.is_empty() {
                        Err(engine_error)
                    } else {
                        Ok(StepEvents {
                            completed,
                            chunks: Vec::new(),
                        })
                    };
                }
            }
        }

        let mut chunks = Vec::new();
        for (request_id, token, lp) in generated {
            let Some(decoder) = self.decoders.get_mut(&request_id) else {
                continue;
            };
            let Some(req) = self.scheduler.get_request_by_id(request_id) else {
                continue;
            };
            let decoded = decoder.push(token).and_then(|piece| {
                let mut text = piece.unwrap_or_default();
                if matches!(req.state, RequestState::Completed) {
                    if let Some(tail) = decoder.finish()? {
                        text.push_str(&tail);
                    }
                }
                Ok(text)
            });
            let text = match decoded {
                Ok(text) => text,
                Err(msg) => {
                    self.scheduler
                        .fail_by_request_id(request_id, &format!("tokenizer decode failed: {msg}"));
                    continue;
                }
            };
            if req.params.stop.is_empty() && req.params.logprobs.is_none() {
                if !text.is_empty() {
                    chunks.push((request_id, text, None));
                }
            } else {
                let chunk = (
                    request_id,
                    text,
                    lp.filter(|_| req.params.logprobs.is_some()),
                );
                let state = self.stream_buffers.entry(request_id).or_default();
                if let Some(stop_byte) = state.push(req, chunk, &mut chunks) {
                    let keep =
                        tokens_before_byte_offset(&req.output_tokens, &*self.tokenizer, stop_byte);
                    // 流式补交付到保留 token 的完整文本边界，保证拼接等于
                    // 截断后的非流式文本（滞后解码器下单 chunk 可能混入
                    // 已被跨界移除 token 的文本，必须按字节切片）。
                    let upto = self
                        .tokenizer
                        .try_decode(&req.output_tokens[..keep])
                        .map(|text| text.len())
                        .unwrap_or(stop_byte);
                    state.flush_to(keep, upto, &mut chunks);
                    self.scheduler.complete_by_stop_sequence(request_id, keep);
                }
            }
        }

        Ok(StepEvents {
            completed: self.collect_completed_requests(),
            chunks,
        })
    }

    /// 排出终态，释放物理 KV、增量解码器和未交付的 stop 前缀。
    pub(crate) fn collect_completed_requests(&mut self) -> Vec<CompletedRequest> {
        let completed_requests = self.scheduler.take_completed_with_seq_ids();
        if completed_requests.is_empty() {
            return Vec::new();
        }

        // 序列已释放逻辑 KV 块，通知后端同步释放其物理 KV 资源。
        let finished_seq_ids: Vec<SeqId> = completed_requests
            .iter()
            .map(|(seq_id, _)| *seq_id)
            .collect();
        self.execution_pipeline
            .sequences_finished(&finished_seq_ids);

        completed_requests
            .into_iter()
            .map(|(_, req)| {
                self.decoders.remove(&req.id);
                self.stream_buffers.remove(&req.id);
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
            .collect()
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
        let mut all_completed = self.collect_completed_requests();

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
        all_completed.extend(self.collect_completed_requests());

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

    /// 当前存活的每请求增量解码器数量（测试用：验证状态随终态清理）。
    #[cfg(test)]
    fn num_live_decoders(&self) -> usize {
        self.decoders.len()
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
