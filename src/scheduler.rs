//! Continuous Batching 调度器
//!
//! 实现请求调度，支持 prefill/decode 阶段管理和内存感知的批次构建。
//!
//! # 核心特性
//!
//! - **Decode 优先调度** - 优先调度 decode 请求以降低延迟
//! - **内存压力感知** - 内存超阈值时拒绝新 prefill
//! - **连续批处理** - 动态组合 prefill 和 decode 请求
//! - **优先级调度（PSERV-112）** - `GenerationParams::priority` 越大越先调度
//!   （prefill 启动、在途 prefill 组合与 decode 内部排序均生效）；
//!   同级保持 FCFS，默认优先级 0
//!
//! # 状态机
//!
//! ```text
//! Pending → Prefill → Decode → Completed
//!                   ↘ Failed
//! ```

use std::collections::{BTreeMap, VecDeque};

use crate::config::EngineConfig;
use crate::error::EngineError;
use crate::kv_cache::KVCacheManager;
use crate::types::{
    CancellationReason, ExecutionOutput, PhysicalBlockRef, Request, RequestId, RequestState,
    SchedulerOutput, SeqId, Sequence, TokenId,
};

/// 保留错误文案前缀；终态分类使用 CancellationReason，不解析此字符串。
pub const CANCEL_REASON_PREFIX: &str = "request cancelled";

#[derive(Debug, Clone)]
struct PendingRequest {
    seq_id: SeqId,
    request: Request,
}

/// Continuous Batching 调度器
///
/// 管理序列生命周期（Pending → Prefill → Decode → Completed/Failed）、
/// KV Cache 资源、以及调度策略（decode 优先、批次约束、内存压力门控）。
pub struct Scheduler {
    config: EngineConfig,
    kv_cache: KVCacheManager,
    pending_queue: VecDeque<PendingRequest>,
    // BTreeMap（而非 HashMap）使调度迭代顺序按 seq_id 单调递增，
    // 即先提交先调度（FCFS），保证公平性并让调度行为可复现。
    prefill_sequences: BTreeMap<SeqId, Sequence>,
    decode_sequences: BTreeMap<SeqId, Sequence>,
    // 携带 seq_id 的终态请求：引擎需要据此通知后端释放物理 KV 资源。
    completed_requests: Vec<(SeqId, Request)>,
    next_seq_id: SeqId,
    under_memory_pressure: bool,
}

impl Scheduler {
    /// 创建调度器
    ///
    /// # Panics
    ///
    /// 要求 `config.block_size > 0`（否则块数计算会除零 panic）。
    /// 经由 `InferenceEngine` 构造时 `EngineConfig::validate` 已保证这一点；
    /// 直接构造底层调度器的调用方需自行确保配置有效。
    pub fn new(config: EngineConfig) -> Self {
        debug_assert!(
            config.block_size > 0,
            "config.block_size must be greater than 0"
        );
        let kv_cache = KVCacheManager::new(config.max_num_blocks, config.block_size);
        Self {
            config,
            kv_cache,
            pending_queue: VecDeque::new(),
            prefill_sequences: BTreeMap::new(),
            decode_sequences: BTreeMap::new(),
            completed_requests: Vec::new(),
            next_seq_id: 1,
            under_memory_pressure: false,
        }
    }

    // === 公共接口 ===

    pub fn add_request(&mut self, request: Request) -> Result<SeqId, EngineError> {
        self.update_memory_pressure();

        if self.under_memory_pressure {
            return Err(EngineError::MemoryPressure);
        }

        let total_sequences = self.pending_queue.len() + self.num_active_sequences();
        if total_sequences >= self.config.max_num_seqs as usize {
            return Err(EngineError::MaxConcurrentSequencesReached(
                self.config.max_num_seqs,
            ));
        }

        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        self.pending_queue
            .push_back(PendingRequest { seq_id, request });
        Ok(seq_id)
    }

    pub fn schedule(&mut self) -> SchedulerOutput {
        let mut output = SchedulerOutput::default();
        let mut total_tokens: u32 = 0;
        let mut num_sequences: u32 = 0;

        self.update_memory_pressure();

        // Priority 1: Schedule decode sequences first (lower latency for in-flight requests)
        for seq_id in self.decode_seq_ids() {
            if num_sequences >= self.config.max_batch_size {
                break;
            }

            if total_tokens.saturating_add(1) > self.config.max_total_tokens {
                break;
            }

            if let Err(reason) = self.grow_decode_sequence(seq_id) {
                self.fail_sequence(seq_id, &reason);
                continue;
            }

            if let Some(sequence) = self.decode_sequences.get(&seq_id) {
                output.decode_sequences.push(sequence.to_scheduled_decode());
                total_tokens = total_tokens.saturating_add(1);
                num_sequences += 1;
            }
        }

        // Priority 2: Schedule prefill sequences（PSERV-112：高优先级先，
        // 同级保持 seq_id 顺序 = FCFS）
        let mut prefill_candidates: Vec<SeqId> = self.prefill_seq_ids();
        prefill_candidates.sort_by_key(|&sid| {
            let prio = self
                .prefill_sequences
                .get(&sid)
                .map(|sq| sq.request.params.priority)
                .unwrap_or(0);
            (std::cmp::Reverse(prio), sid)
        });
        for seq_id in prefill_candidates {
            if num_sequences >= self.config.max_batch_size {
                break;
            }

            let (prefill_tokens, blocks_needed) = match self.prefill_sequences.get(&seq_id) {
                Some(sequence) => {
                    let tokens = sequence.request.input_tokens.len() as u32;
                    (tokens, self.config.blocks_for_tokens(tokens))
                }
                None => continue,
            };

            if prefill_tokens > self.config.max_total_tokens {
                let reason = format!(
                    "Input tokens {} exceed max_total_tokens {}",
                    prefill_tokens, self.config.max_total_tokens
                );
                self.fail_sequence(seq_id, &reason);
                continue;
            }

            if blocks_needed > self.config.max_num_blocks {
                let reason = format!(
                    "Required blocks {} exceed max_num_blocks {}",
                    blocks_needed, self.config.max_num_blocks
                );
                self.fail_sequence(seq_id, &reason);
                continue;
            }

            // continue 而非 break：装不下本步的大 prefill 不应阻塞后面的小 prefill
            if total_tokens.saturating_add(prefill_tokens) > self.config.max_total_tokens {
                continue;
            }

            if let Some(sequence) = self.prefill_sequences.get(&seq_id) {
                output
                    .prefill_sequences
                    .push(sequence.to_scheduled_prefill());
                total_tokens = total_tokens.saturating_add(prefill_tokens);
                num_sequences += 1;
            }
        }

        // Priority 3: Start new prefills from pending queue (if not under memory pressure)
        if !self.under_memory_pressure {
            // PSERV-112：先按优先级稳定排序（高优先级在前，同级保持 FCFS），
            // 直接就地排序避免每步整队 drain/collect 重分配。
            self.pending_queue
                .make_contiguous()
                .sort_by_key(|p| (std::cmp::Reverse(p.request.params.priority), p.seq_id));

            // 只扫描"进入本步时"的队列长度一轮：装不下的请求 push_back 留到后续步骤，
            // 而不是 push_front + break——否则一个大 prefill 会永久挡住后面的小 prefill。
            // 这也让内存预算不足的候选能被跳过，尝试后面的小请求。
            let pending_count = self.pending_queue.len();
            for _ in 0..pending_count {
                let Some(pending) = self.pending_queue.pop_front() else {
                    break;
                };
                let (seq_id, request) = (pending.seq_id, pending.request);

                if num_sequences >= self.config.max_batch_size {
                    self.pending_queue
                        .push_back(PendingRequest { seq_id, request });
                    continue;
                }

                let prefill_tokens = request.input_tokens.len() as u32;
                if prefill_tokens > self.config.max_total_tokens {
                    let mut failed_request = request;
                    failed_request.state = RequestState::Failed(format!(
                        "Input tokens {} exceed max_total_tokens {}",
                        prefill_tokens, self.config.max_total_tokens
                    ));
                    self.completed_requests.push((seq_id, failed_request));
                    continue;
                }

                let blocks_needed = self.config.blocks_for_tokens(prefill_tokens);
                if blocks_needed > self.config.max_num_blocks {
                    let mut failed_request = request;
                    failed_request.state = RequestState::Failed(format!(
                        "Required blocks {} exceed max_num_blocks {}",
                        blocks_needed, self.config.max_num_blocks
                    ));
                    self.completed_requests.push((seq_id, failed_request));
                    continue;
                }

                if total_tokens.saturating_add(prefill_tokens) > self.config.max_total_tokens {
                    self.pending_queue
                        .push_back(PendingRequest { seq_id, request });
                    continue;
                }

                // 永久不可调度：所需块数超过内存水位线上限，池子即使完全空闲
                // 也无法容纳（has_prefill_budget 会永远返回 false）。若放回
                // pending_queue，has_pending_work() 恒真而每步零进展，服务层
                // 的 engine_loop 将无限空转（B12 服务层）。因此直接失败并给出
                // 明确错误，而不是反复重试。
                let stats = self.kv_cache.get_memory_stats();
                let watermark_blocks =
                    (stats.total_blocks as f32 * self.config.memory_threshold).floor() as u32;
                if blocks_needed > watermark_blocks {
                    let mut failed_request = request;
                    failed_request.state = RequestState::Failed(format!(
                        "Required blocks {blocks_needed} exceed memory watermark \
                         {watermark_blocks} (max_num_blocks {}, threshold {}); \
                         this prompt can never be scheduled",
                        self.config.max_num_blocks, self.config.memory_threshold
                    ));
                    self.completed_requests.push((seq_id, failed_request));
                    continue;
                }

                // 内存水位线 + decode 增长预留：预算不足的候选延后，而不是把池子打满
                // 或让下一步 decode 增长时 OOM。（此处仅剩"其他序列占用中"的临时等待。）
                if !self.has_prefill_budget(blocks_needed, &request) {
                    self.pending_queue
                        .push_back(PendingRequest { seq_id, request });
                    continue;
                }

                match self.try_start_prefill(seq_id, request) {
                    Ok(seq_id) => {
                        if let Some(sequence) = self.prefill_sequences.get(&seq_id) {
                            output
                                .prefill_sequences
                                .push(sequence.to_scheduled_prefill());
                            total_tokens = total_tokens.saturating_add(prefill_tokens);
                            num_sequences += 1;
                        }
                    }
                    Err((seq_id, request)) => {
                        self.pending_queue.push_back(PendingRequest {
                            seq_id,
                            request: *request,
                        });
                        continue;
                    }
                }
            }
        }

        output.total_tokens = total_tokens;
        output
    }

    pub fn update_sequences(&mut self, outputs: &ExecutionOutput, eos_token_id: TokenId) {
        let mut to_complete = Vec::new();
        let mut to_fail = Vec::new();
        let max_model_len = self.config.max_model_len as usize;

        for (i, &seq_id) in outputs.seq_ids.iter().enumerate() {
            let Some(next_token) = outputs.next_tokens.get(i).copied() else {
                to_fail.push((
                    seq_id,
                    format!("Malformed execution output: missing next token for seq_id {seq_id}"),
                ));
                continue;
            };

            if self.prefill_sequences.contains_key(&seq_id) {
                self.transition_prefill_to_decode(seq_id);
            }

            if let Some(sequence) = self.decode_sequences.get_mut(&seq_id) {
                sequence.request.output_tokens.push(next_token);
                // 累积 logprobs（仅请求启用时；后端未提供则跳过）
                if sequence.request.params.logprobs.is_some() {
                    if let Some(Some(lp)) = outputs.logprobs.get(i) {
                        sequence.request.logprobs.push(lp.clone());
                    }
                }
                sequence.num_generated_tokens += 1;

                if sequence.request.total_tokens() >= max_model_len
                    || sequence.request.is_complete(eos_token_id)
                {
                    to_complete.push(seq_id);
                }
            } else {
                to_fail.push((
                    seq_id,
                    format!("Malformed execution output: unknown seq_id {seq_id}"),
                ));
            }
        }

        for (seq_id, reason) in to_fail {
            self.fail_sequence(seq_id, &reason);
        }
        for seq_id in to_complete {
            self.complete_sequence(seq_id);
        }
    }

    /// 排出所有终态请求（兼容旧调用方，丢弃 seq_id）。
    pub fn get_completed(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.completed_requests)
            .into_iter()
            .map(|(_, request)| request)
            .collect()
    }

    /// 排出所有终态请求并携带其 seq_id（引擎据此通知后端释放物理 KV）。
    pub fn take_completed_with_seq_ids(&mut self) -> Vec<(SeqId, Request)> {
        std::mem::take(&mut self.completed_requests)
    }

    /// 按 request_id 只读查询请求（pending / prefill / decode / 已完成的缓冲）。
    ///
    /// 完成但尚未被 `get_completed` 取走的请求也可查到：本步 push 循环
    /// 需要在请求完成（序列已移出）后仍能读取其最后一个 token 的 logprobs。
    pub fn get_request_by_id(&self, request_id: RequestId) -> Option<&Request> {
        self.pending_queue
            .iter()
            .find(|p| p.request.id == request_id)
            .map(|p| &p.request)
            .or_else(|| {
                self.prefill_sequences
                    .values()
                    .chain(self.decode_sequences.values())
                    .find(|seq| seq.request.id == request_id)
                    .map(|seq| &seq.request)
            })
            .or_else(|| {
                self.completed_requests
                    .iter()
                    .find(|(_, r)| r.id == request_id)
                    .map(|(_, r)| r)
            })
    }

    /// 因命中 stop 序列而终止请求（PSERV-105）：
    /// 把输出 token 截断到 stop 序列之前、标记 `stop_sequence_hit` 并完成。
    /// 命中 prefill/decode 请求时走正常完成路径；请求若已在同一 step 因
    /// max_tokens 到达而被移入 completed_requests，则就地截断该终态记录
    /// （KV 已释放，不再重复完成）。返回是否找到了对应请求。
    pub fn complete_by_stop_sequence(&mut self, request_id: RequestId, keep_tokens: usize) -> bool {
        let seq_id = self
            .prefill_sequences
            .values()
            .chain(self.decode_sequences.values())
            .find(|seq| seq.request.id == request_id)
            .map(|seq| seq.seq_id);
        match seq_id {
            Some(seq_id) => {
                if let Some(seq) = self
                    .prefill_sequences
                    .get_mut(&seq_id)
                    .or_else(|| self.decode_sequences.get_mut(&seq_id))
                {
                    seq.request.output_tokens.truncate(keep_tokens);
                    seq.request.logprobs.truncate(keep_tokens);
                    seq.request.stop_sequence_hit = true;
                }
                self.complete_sequence(seq_id);
                true
            }
            None => {
                // max_tokens 与本步 stop 命中重叠：update_sequences 已把请求
                // 移入 completed_requests，必须截断已排队的终态，避免 stop
                // 文本泄漏到非流式响应或 decoder.finish() 的尾块中。
                if let Some((_, req)) = self
                    .completed_requests
                    .iter_mut()
                    .find(|(_, r)| r.id == request_id)
                {
                    req.output_tokens.truncate(keep_tokens);
                    req.logprobs.truncate(keep_tokens);
                    req.stop_sequence_hit = true;
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn has_pending_work(&self) -> bool {
        !self.pending_queue.is_empty()
            || !self.prefill_sequences.is_empty()
            || !self.decode_sequences.is_empty()
    }

    pub fn get_memory_utilization(&self) -> f32 {
        self.kv_cache.get_memory_stats().utilization()
    }

    /// 与后端能力对账：把调度上限收敛到后端真实可执行的批量。
    /// 调度器据此不再发出后端跑不动的 batch（否则超出部分只能逐序列
    /// 失败，而非排队等待下一轮）。
    pub fn reconcile_backend_batch_cap(&mut self, max_batch_seqs: usize) {
        let cap = max_batch_seqs.min(u32::MAX as usize) as u32;
        if self.config.max_batch_size > cap {
            log::warn!(
                "scheduler max_batch_size={} exceeds backend cap {}; clamping",
                self.config.max_batch_size,
                cap
            );
            self.config.max_batch_size = cap;
        }
    }

    pub fn fail_sequences<I>(&mut self, seq_ids: I, reason: &str)
    where
        I: IntoIterator<Item = SeqId>,
    {
        for seq_id in seq_ids {
            self.fail_sequence(seq_id, reason);
        }
    }

    #[cfg(test)]
    fn get_sequence(&self, seq_id: SeqId) -> Option<&Sequence> {
        self.prefill_sequences
            .get(&seq_id)
            .or_else(|| self.decode_sequences.get(&seq_id))
    }

    pub fn num_active_sequences(&self) -> usize {
        self.prefill_sequences.len() + self.decode_sequences.len()
    }

    /// 按 request_id 取消请求：无论它处于 pending、prefill 还是 decode，
    /// 都将其标记取消并释放 KV 资源。返回是否真的取消到了东西。
    pub fn cancel_by_request_id(&mut self, request_id: RequestId) -> bool {
        self.cancel_by_request_id_with_reason(request_id, CancellationReason::ClientDisconnected)
    }

    pub fn cancel_by_request_id_with_reason(
        &mut self,
        request_id: RequestId,
        reason: CancellationReason,
    ) -> bool {
        self.terminate_by_request_id(request_id, RequestState::Cancelled(reason))
    }

    /// 按 request_id 将请求标记为失败（释放 KV 资源），失败原因随请求排出。
    /// 返回是否找到了对应请求。
    pub fn fail_by_request_id(&mut self, request_id: RequestId, reason: &str) -> bool {
        // 最后一个 token 的增量解码发生在 update_sequences 之后。若已完成，
        // 只修正尚未派发的成功终态，避免重复释放 KV 或覆盖取消原因。
        if let Some((_, req)) = self
            .completed_requests
            .iter_mut()
            .find(|(_, req)| req.id == request_id && matches!(req.state, RequestState::Completed))
        {
            req.state = RequestState::Failed(reason.to_string());
            return true;
        }
        self.terminate_by_request_id(request_id, RequestState::Failed(reason.to_string()))
    }

    fn terminate_by_request_id(&mut self, request_id: RequestId, state: RequestState) -> bool {
        let seq_id = self
            .pending_queue
            .iter()
            .find(|p| p.request.id == request_id)
            .map(|p| p.seq_id)
            .or_else(|| {
                self.prefill_sequences
                    .values()
                    .chain(self.decode_sequences.values())
                    .find(|seq| seq.request.id == request_id)
                    .map(|seq| seq.seq_id)
            });
        match seq_id {
            Some(seq_id) => {
                self.terminate_sequence(seq_id, state);
                true
            }
            None => false,
        }
    }

    /// 把等待队列中的全部请求标记为失败（stall 兜底）。
    ///
    /// 服务层检测到连续空转（无完成排出、无活跃序列，pending 却非空）时调用：
    /// 此时 pending 请求因 KV 预算/块不足而永远无法启动，若不主动失败，
    /// `has_pending_work()` 恒真而每步零进展，engine_loop 会无限忙等。
    /// 返回被失败处理的请求数。
    pub fn fail_pending_requests(&mut self, reason: &str) -> usize {
        let mut failed = 0;
        for pending in self.pending_queue.drain(..) {
            let mut request = pending.request;
            request.state = RequestState::Failed(format!("{reason}（request {}）", request.id));
            self.completed_requests.push((pending.seq_id, request));
            failed += 1;
        }
        failed
    }

    #[cfg(test)]
    fn is_in_exactly_one_queue(&self, seq_id: SeqId) -> bool {
        let in_pending = self.pending_queue.iter().any(|p| p.seq_id == seq_id);
        let in_prefill = self.prefill_sequences.contains_key(&seq_id);
        let in_decode = self.decode_sequences.contains_key(&seq_id);
        let count = [in_pending, in_prefill, in_decode]
            .iter()
            .filter(|&&flag| flag)
            .count();
        count == 1
    }

    #[cfg(test)]
    fn has_prefill_sequence(&self, seq_id: SeqId) -> bool {
        self.prefill_sequences.contains_key(&seq_id)
    }

    #[cfg(test)]
    fn has_decode_sequence(&self, seq_id: SeqId) -> bool {
        self.decode_sequences.contains_key(&seq_id)
    }

    #[cfg(test)]
    fn has_pending_request(&self, seq_id: SeqId) -> bool {
        self.pending_queue.iter().any(|p| p.seq_id == seq_id)
    }

    #[cfg(test)]
    fn num_decode_sequences(&self) -> usize {
        self.decode_sequences.len()
    }

    // === 内部方法 ===

    fn update_memory_pressure(&mut self) {
        let stats = self.kv_cache.get_memory_stats();
        self.under_memory_pressure = stats.utilization() >= self.config.memory_threshold;
    }

    /// 本步采样出的 token 只有在下步继续 decode 时才写入 KV。
    fn needs_decode_reserve(&self, request: &Request, blocks: u32) -> bool {
        let next_len = request.total_tokens() + 1;
        request.output_tokens.len() + 1 < request.params.max_tokens as usize
            && next_len < self.config.max_model_len as usize
            && self.config.blocks_for_tokens(next_len as u32) > blocks
    }

    /// 在途序列在下一个 decode 步需要的新增块数。
    fn next_step_growth_reserve(&self) -> u32 {
        self.prefill_sequences
            .values()
            .chain(self.decode_sequences.values())
            .filter(|seq| self.needs_decode_reserve(&seq.request, seq.logical_blocks.len() as u32))
            .count() as u32
    }

    /// 启动一个 prefill 是否安全（高水位线 + 即时 decode 增长预留）。
    fn has_prefill_budget(&self, blocks_needed: u32, request: &Request) -> bool {
        let stats = self.kv_cache.get_memory_stats();
        let used_after = stats.used_blocks.saturating_add(blocks_needed);
        let free_after = stats.free_blocks.saturating_sub(blocks_needed);
        // 单个 prompt 占满整池时，等待不会增加容量。允许首步命中 EOS/stop，
        // 若真的需要下一块，grow_decode_sequence 会返回该序列的分配错误。
        let candidate_growth =
            blocks_needed < stats.total_blocks && self.needs_decode_reserve(request, blocks_needed);
        let reserve = self.next_step_growth_reserve() + u32::from(candidate_growth);
        let watermark_ok = (used_after as f32)
            <= (stats.total_blocks as f32 * self.config.memory_threshold).floor();
        watermark_ok && free_after >= reserve
    }

    fn try_start_prefill(
        &mut self,
        seq_id: SeqId,
        request: Request,
    ) -> Result<SeqId, (SeqId, Box<Request>)> {
        let num_tokens = request.input_tokens.len() as u32;
        let blocks_needed = self.config.blocks_for_tokens(num_tokens);

        if !self.kv_cache.can_allocate(blocks_needed) {
            return Err((seq_id, Box::new(request)));
        }

        if self.kv_cache.allocate_sequence(seq_id, num_tokens).is_err() {
            return Err((seq_id, Box::new(request)));
        }

        let mut sequence = Sequence::new(seq_id, request);
        sequence.request.state = RequestState::Prefill;

        if let Some(block_table) = self.kv_cache.get_block_table(seq_id) {
            sequence.logical_blocks = block_table
                .iter()
                .map(|&block_idx| PhysicalBlockRef { block_idx })
                .collect();
        }

        self.prefill_sequences.insert(seq_id, sequence);
        Ok(seq_id)
    }

    fn grow_decode_sequence(&mut self, seq_id: SeqId) -> Result<(), String> {
        let Some(seq) = self.decode_sequences.get(&seq_id) else {
            return Err(format!("Decode sequence not found: {seq_id}"));
        };

        let current_blocks = seq.logical_blocks.len() as u32;
        // decode_position() == context_len() - 1，本步只写入这一位置。
        let blocks_needed = self.config.blocks_for_tokens(seq.context_len());

        if blocks_needed > current_blocks {
            match self.kv_cache.allocate_block(seq_id) {
                Ok(physical_ref) => {
                    let Some(sequence) = self.decode_sequences.get_mut(&seq_id) else {
                        return Err(format!("Decode sequence not found: {seq_id}"));
                    };
                    sequence.logical_blocks.push(physical_ref);
                }
                Err(err) => {
                    return Err(format!("Failed to allocate KV block: {}", err));
                }
            }
        }
        Ok(())
    }

    fn transition_prefill_to_decode(&mut self, seq_id: SeqId) {
        if let Some(mut sequence) = self.prefill_sequences.remove(&seq_id) {
            sequence.request.state = RequestState::Decode;
            self.decode_sequences.insert(seq_id, sequence);
        }
    }

    fn complete_sequence(&mut self, seq_id: SeqId) {
        if let Some(mut sequence) = self.decode_sequences.remove(&seq_id) {
            sequence.request.state = RequestState::Completed;
            self.kv_cache.free_sequence(seq_id);
            self.completed_requests.push((seq_id, sequence.request));
            return;
        }

        if let Some(mut sequence) = self.prefill_sequences.remove(&seq_id) {
            sequence.request.state = RequestState::Completed;
            self.kv_cache.free_sequence(seq_id);
            self.completed_requests.push((seq_id, sequence.request));
        }
    }

    fn fail_sequence(&mut self, seq_id: SeqId, reason: &str) {
        self.terminate_sequence(seq_id, RequestState::Failed(reason.to_string()));
    }

    fn terminate_sequence(&mut self, seq_id: SeqId, state: RequestState) {
        if let Some(mut sequence) = self.decode_sequences.remove(&seq_id) {
            sequence.request.state = state;
            self.kv_cache.free_sequence(seq_id);
            self.completed_requests.push((seq_id, sequence.request));
            return;
        }

        if let Some(mut sequence) = self.prefill_sequences.remove(&seq_id) {
            sequence.request.state = state;
            self.kv_cache.free_sequence(seq_id);
            self.completed_requests.push((seq_id, sequence.request));
            return;
        }

        if let Some(index) = self.pending_queue.iter().position(|p| p.seq_id == seq_id) {
            if let Some(mut pending) = self.pending_queue.remove(index) {
                pending.request.state = state;
                self.completed_requests.push((seq_id, pending.request));
            }
        }
    }

    /// decode 序列按 priority 降序（同级保持 seq_id 顺序 = FCFS），
    /// 与 prefill 的优先级语义一致，避免高优先级在途请求的尾延迟被同级排队掩盖。
    fn decode_seq_ids(&self) -> Vec<SeqId> {
        let mut ids: Vec<SeqId> = self.decode_sequences.keys().copied().collect();
        ids.sort_by_key(|&sid| {
            let prio = self
                .decode_sequences
                .get(&sid)
                .map(|sq| sq.request.params.priority)
                .unwrap_or(0);
            (std::cmp::Reverse(prio), sid)
        });
        ids
    }

    fn prefill_seq_ids(&self) -> Vec<SeqId> {
        self.prefill_sequences.keys().copied().collect()
    }
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
