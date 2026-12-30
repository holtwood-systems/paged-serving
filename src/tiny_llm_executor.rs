//! tiny-llm（C++/CUDA）真实执行后端适配器（里程碑 4）。
//!
//! 实现 [`GPUExecutorTrait`]：把引擎调度的 [`ExecutionBatch`] 经 C ABI
//! （[`crate::tiny_llm_ffi`]）交给 tiny-llm 步进执行。
//!
//! # 边界（策略 1：分页 KV，默认）
//! - `block_tables` / `num_blocks` 真实上传给 tiny-llm，tiny-llm 侧按块表
//!   scatter/gather 写入分页 KV 池（max_num_blocks 由 [`EngineConfig`] 配置，
//!   默认 1024，即默认启用策略 1）；
//! - 首次出现时登记序列，容量由共享块池及模型长度限制；
//! - 仅支持 greedy 采样（[`ExecutorCapabilities::GREEDY_ONLY`]）；
//! - tokenizer 必须与 tiny-llm 加载的模型词表一致。
//!
//! # 策略 2（连续 KV）fallback
//! 设置环境变量 `PAGED_SERVING_TINY_LLM_STRATEGY=2` 时强制 `max_num_blocks=0`，
//! tiny-llm 走连续 KV，`block_tables` / `num_blocks` 传 null（行为同 D1b）。
//!
//! # 容量调节（环境变量）
//! - `PAGED_SERVING_TINY_LLM_MAX_SEQS`：最大并发序列数（默认 4）。单序列 KV
//!   按 max_seq_len 预分配，该值决定 KV 池显存占用；显存充裕时可上调以做
//!   更高并发的压测（如 6GB 卡跑 0.5B 模型时并发 8 可容纳）。
//! - `PAGED_SERVING_TINY_LLM_DECODE_RESERVE` 仅影响连续 KV。每序列在
//!   prompt 长度上增加此预留量（默认 512），容量下限为 64。首个输出 token
//!   由 prefill 产生，后续每次 decode 写入一个位置。
//!   非法值（非整数）记录警告并回退默认值。
//!
//! 仅在 `tiny-llm` cargo feature 下编译，且需 `TINY_LLM_DIR` 指向
//! 已构建的 tiny-llm 静态库（见 build.rs）。

use crate::config::EngineConfig;
use crate::error::EngineError;
use crate::gpu_executor::{ExecutorCapabilities, GPUExecutorTrait};
use crate::tiny_llm_ffi::symbols;
use crate::tiny_llm_ffi::{TinyLlmConfig, TinyLlmHandle};
use crate::types::{ExecutionBatch, ExecutionOutput, SeqId, TokenId};
use std::collections::{hash_map::Entry, HashMap};
use std::ffi::CString;
use std::os::raw::c_int;

/// decode 预留 token 数默认值（allocate 时 context_len + 该值）。
const DEFAULT_DECODE_RESERVE: i32 = 512;

/// 最大并发序列默认值。tiny-llm 单 slot KV 按 max_seq_len 预分配
///（0.5B 模型 max_seq_len=32768 时 ~400MB/序列），适配器把最大并发序列
/// clamp 到此值，避免 KV pool 超出显存；显存充裕时可经环境变量上调。
const DEFAULT_MAX_CONCURRENT_SEQS: i32 = 4;

/// 连续 KV（策略 2）fallback 开关：`PAGED_SERVING_TINY_LLM_STRATEGY=2`。
const STRATEGY2_ENV: &str = "PAGED_SERVING_TINY_LLM_STRATEGY";

/// 最大并发序列调节：`PAGED_SERVING_TINY_LLM_MAX_SEQS=<n>`（默认 4，下限 1）。
const MAX_SEQS_ENV: &str = "PAGED_SERVING_TINY_LLM_MAX_SEQS";

/// decode 预留调节：`PAGED_SERVING_TINY_LLM_DECODE_RESERVE=<n>`（默认 512，下限 0）。
const DECODE_RESERVE_ENV: &str = "PAGED_SERVING_TINY_LLM_DECODE_RESERVE";

/// 后端最大并发序列容量（`PAGED_SERVING_TINY_LLM_MAX_SEQS`，默认 4，下限 1）。
pub fn backend_max_seqs() -> u32 {
    env_i32_or(MAX_SEQS_ENV, DEFAULT_MAX_CONCURRENT_SEQS).max(1) as u32
}

/// 把调度器配置夹到后端容量：准入上限与单批上限都不得超过后端可执行
/// 大小，否则过载请求会在 batch 组层被后端拒绝（500），而不是在准入
/// 阶段收到 429。
pub fn clamp_config_to_backend(config: &mut EngineConfig) {
    clamp_config(config, backend_max_seqs());
}

fn clamp_config(config: &mut EngineConfig, backend_max: u32) {
    config.max_num_seqs = config.max_num_seqs.min(backend_max);
    config.max_batch_size = config.max_batch_size.min(backend_max);
}

/// 读取 i32 环境变量；缺失/非法值回退默认（非法值记警告，避免静默误配置）。
fn env_i32_or(name: &str, default: i32) -> i32 {
    match std::env::var(name) {
        Ok(v) => match v.trim().parse::<i32>() {
            Ok(n) => n,
            Err(_) => {
                log::warn!("{name}={v:?} 不是合法整数，回退默认 {default}");
                default
            }
        },
        Err(_) => default,
    }
}

struct Allocation {
    id: c_int,
    capacity: i32,
}

// 调度器的 u64 序列号会持续增长。C 接口只需区分同时存活的序列。
#[derive(Default)]
struct SequenceSlots {
    active: HashMap<SeqId, Allocation>,
    recycled: Vec<c_int>,
}

impl SequenceSlots {
    fn get_or_allocate(
        &mut self,
        sid: SeqId,
        capacity: i32,
        allocate: impl FnOnce(c_int) -> c_int,
    ) -> Result<c_int, EngineError> {
        let count = self.active.len();
        match self.active.entry(sid) {
            Entry::Occupied(entry) => Ok(entry.get().id),
            Entry::Vacant(entry) => {
                // 没有空闲编号时，活跃编号恰好占满 0..count。
                let id = self.recycled.last().copied().unwrap_or(count as c_int);
                if allocate(id) != 0 {
                    return Err(EngineError::BackendError(format!(
                        "tinyllm_allocate_sequence({id}) failed for sequence {sid}"
                    )));
                }
                self.recycled.pop();
                entry.insert(Allocation { id, capacity });
                Ok(id)
            }
        }
    }

    fn release(&mut self, sid: SeqId, free: impl FnOnce(c_int) -> c_int) {
        if let Entry::Occupied(entry) = self.active.entry(sid) {
            let id = entry.get().id;
            let rc = free(id);
            if rc != 0 {
                log::warn!("tinyllm_free_sequence({id}) failed for sequence {sid} rc={rc}");
                return;
            }
            entry.remove();
            self.recycled.push(id);
        }
    }
}

/// tiny-llm 真实执行后端。
pub struct TinyLlmExecutor {
    handle: *mut TinyLlmHandle,
    slots: SequenceSlots,
    /// 是否走策略 1（分页 KV）。false = 策略 2 fallback（块表传 null）。
    paged: bool,
    /// 后端 batch 上限（config.max_batch_size clamp 到显存可承受范围），
    /// 用于 `execute` 的 batch 超限前置检查（B1）。
    max_batch_size: i32,
    /// decode 预留 token 数（`PAGED_SERVING_TINY_LLM_DECODE_RESERVE`，默认 512）。
    decode_reserve: i32,
}

impl TinyLlmExecutor {
    /// 加载模型并构建后端（失败返回 [`EngineError::BackendError`]）。
    pub fn new(model_path: &str, config: EngineConfig) -> Result<Self, EngineError> {
        // 维度字段由 GGUF 提取，仅 block_size / max_batch_size / max_num_blocks
        // 生效；max_batch_size clamp 到显存可承受范围。
        // 策略 1（分页 KV）为默认：max_num_blocks = config（默认 1024）。
        // `PAGED_SERVING_TINY_LLM_STRATEGY=2` 强制策略 2（连续 KV，max_num_blocks=0）。
        let force_strategy2 = std::env::var(STRATEGY2_ENV)
            .map(|v| v == "2")
            .unwrap_or(false);
        let paged = !force_strategy2;
        // 容量调节：显存充裕时可上调并发序列数；长生成场景可上调 decode 预留。
        let max_concurrent_seqs = env_i32_or(MAX_SEQS_ENV, DEFAULT_MAX_CONCURRENT_SEQS).max(1);
        let decode_reserve = env_i32_or(DECODE_RESERVE_ENV, DEFAULT_DECODE_RESERVE).max(0);
        // 后端 batch 上限应来自调度器侧的单次调度上限（config.max_batch_size），
        // 而非全局并发上限 max_num_seqs；再 clamp 到显存可承受范围。
        // 同时保存到结构体，供 execute 前置检查使用。
        let max_batch_size = config.max_batch_size.min(max_concurrent_seqs as u32) as c_int;
        let ccfg = TinyLlmConfig {
            hidden_dim: 0,
            num_layers: 0,
            num_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            vocab_size: 0,
            block_size: config.block_size as c_int,
            max_batch_size,
            max_num_blocks: if paged {
                config.max_num_blocks as c_int
            } else {
                0
            },
        };
        let path = CString::new(model_path)
            .map_err(|_| EngineError::BackendError("model path contains NUL".into()))?;
        let mut err_buf = [0i8; 512];
        let handle = unsafe {
            symbols::tinyllm_load(
                path.as_ptr(),
                &ccfg,
                err_buf.as_mut_ptr(),
                err_buf.len() as c_int,
            )
        };
        if handle.is_null() {
            let msg = err_buf
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8 as char)
                .collect::<String>();
            return Err(EngineError::BackendError(format!(
                "tinyllm_load failed: {msg}"
            )));
        }
        Ok(Self {
            handle,
            slots: SequenceSlots::default(),
            paged,
            max_batch_size,
            decode_reserve,
        })
    }

    /// 单序列首次分配的 KV token 容量：context_len + decode_reserve（下限 64）。
    /// 独立成纯函数以便单元测试锁定该契约（B15）。
    fn alloc_tokens_for(context_len: u32, decode_reserve: i32) -> i32 {
        decode_reserve.saturating_add_unsigned(context_len).max(64)
    }
}

// 裸指针只在本后端内使用（引擎单线程驱动 step），跨线程不共享。
unsafe impl Send for TinyLlmExecutor {}

impl Drop for TinyLlmExecutor {
    fn drop(&mut self) {
        unsafe { symbols::tinyllm_free(self.handle) }
    }
}

// Rust 的扁平数组包含每行声明的 token。先校验布局，再过滤不能送进
// ABI 的行，避免部分分配后才发现整批错位。
fn viable_rows(
    batch: &ExecutionBatch,
    paged: bool,
    batch_cap: usize,
    allocated: &HashMap<SeqId, Allocation>,
) -> Result<Vec<bool>, EngineError> {
    let n = batch.num_sequences();
    let total_len: usize = batch.seq_lens.iter().map(|&l| l as usize).sum();
    if total_len != batch.input_tokens.len()
        || total_len != batch.positions.len()
        || batch.seq_lens.len() != n
        || batch.is_prefill.len() != n
        || batch.context_lens.len() != n
        || (paged && batch.block_tables.len() != n)
    {
        return Err(EngineError::BackendError(
            "malformed ExecutionBatch: arrays misaligned with seq_lens".into(),
        ));
    }

    if n > batch_cap {
        log::warn!(
            "batch size {n} exceeds backend cap {batch_cap}; excess sequences fail this step"
        );
    }
    let mut viable = vec![false; n];
    for (i, &sid) in batch.seq_ids.iter().take(batch_cap).enumerate() {
        let len = batch.seq_lens[i];
        if len == 0 || (!batch.is_prefill[i] && len != 1) {
            log::warn!("sequence {sid} has invalid input length {len}");
            continue;
        }
        if paged {
            if batch.block_tables[i].is_empty() {
                log::warn!("sequence {sid} has empty block table, excluded from step");
                continue;
            }
        } else if let Some(&Allocation { capacity, .. }) = allocated.get(&sid) {
            // context_len 已包含本步写入的 token，最后一个位置仍可用。
            let ctx = batch.context_lens[i];
            if ctx > capacity as u32 {
                log::warn!("sequence {sid} exceeds contiguous KV capacity ({ctx} > {capacity})");
                continue;
            }
        }
        viable[i] = true;
    }
    Ok(viable)
}

impl GPUExecutorTrait for TinyLlmExecutor {
    fn execute(&mut self, batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        if batch.is_empty() {
            return Ok(ExecutionOutput::default());
        }
        let mut viable = viable_rows(
            batch,
            self.paged,
            self.max_batch_size as usize,
            &self.slots.active,
        )?;
        let mut seq_ids =
            Vec::with_capacity(batch.num_sequences().min(self.max_batch_size as usize));
        for (i, &sid) in batch.seq_ids.iter().enumerate() {
            if !viable[i] {
                continue;
            }
            let capacity = Self::alloc_tokens_for(batch.context_lens[i], self.decode_reserve);
            match self.slots.get_or_allocate(sid, capacity, |id| unsafe {
                symbols::tinyllm_allocate_sequence(self.handle, id, capacity)
            }) {
                Ok(id) => seq_ids.push(id),
                Err(e) => {
                    log::warn!("sequence {sid} allocation failed, excluded from step: {e}");
                    viable[i] = false;
                }
            }
        }

        // 只为可执行序列构建扁平化输入数组（token 切片按 seq_lens 对齐）。
        let m = seq_ids.len();
        if m == 0 {
            return Ok(ExecutionOutput::default());
        }
        let mut input_tokens: Vec<c_int> = Vec::new();
        let mut positions: Vec<c_int> = Vec::new();
        let mut seq_lens: Vec<c_int> = Vec::with_capacity(m);
        let mut is_prefill: Vec<u8> = Vec::with_capacity(m);
        let mut block_tables_flat: Vec<c_int> = Vec::new();
        let mut num_blocks: Vec<c_int> = Vec::with_capacity(m);
        let mut offset = 0usize;
        for (i, &v) in viable.iter().enumerate() {
            let len = batch.seq_lens[i] as usize;
            if v {
                input_tokens.extend(
                    batch.input_tokens[offset..offset + len]
                        .iter()
                        .map(|&t| t as c_int),
                );
                positions.extend(
                    batch.positions[offset..offset + len]
                        .iter()
                        .map(|&p| p as c_int),
                );
                seq_lens.push(len as c_int);
                is_prefill.push(batch.is_prefill[i] as u8);
                if self.paged {
                    let bt = &batch.block_tables[i];
                    num_blocks.push(bt.len() as c_int);
                    block_tables_flat.extend(bt.iter().map(|&b| b as c_int));
                }
            }
            offset += len;
        }

        let bt_ptr = if self.paged {
            block_tables_flat.as_ptr()
        } else {
            std::ptr::null()
        };
        let nb_ptr = if self.paged {
            num_blocks.as_ptr()
        } else {
            std::ptr::null()
        };

        let mut next_tokens = vec![0i32; m];
        let mut seq_status = vec![-1i32; m]; // ABI v3 逐序列状态出参
        let rc = unsafe {
            symbols::tinyllm_step(
                self.handle,
                seq_ids.as_ptr(),
                input_tokens.as_ptr(),
                positions.as_ptr(),
                seq_lens.as_ptr(),
                bt_ptr,
                nb_ptr,
                is_prefill.as_ptr(),
                m as c_int,
                next_tokens.as_mut_ptr(),
                std::ptr::null_mut(),
                0,
                seq_status.as_mut_ptr(),
            )
        };
        // rc != 0 仅表示调用级违约（无法归因到单序列），整批失败仍成立。
        if rc != 0 {
            return Err(EngineError::BackendError(format!(
                "tinyllm_step failed rc={rc}"
            )));
        }

        // 逐序列拆分：seq_status==TLLM_SEQ_OK 的序列产出 token；其余由
        // 引擎按缺失判定失败（输出中不含失败 seq_id）。
        let mut out_seqs: Vec<SeqId> = Vec::with_capacity(m);
        let mut out_tokens: Vec<TokenId> = Vec::with_capacity(m);
        let submitted = batch
            .seq_ids
            .iter()
            .zip(viable)
            .filter_map(|(&sid, ok)| ok.then_some(sid));
        for (i, sid) in submitted.enumerate() {
            if seq_status[i] == 0 {
                out_seqs.push(sid);
                out_tokens.push(next_tokens[i] as TokenId);
            } else {
                log::warn!(
                    "tinyllm_step: sequence {sid} failed (backend id={}, seq_status={})",
                    seq_ids[i],
                    seq_status[i]
                );
            }
        }

        Ok(ExecutionOutput {
            next_tokens: out_tokens,
            seq_ids: out_seqs,
            logprobs: Vec::new(),
        })
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        ExecutorCapabilities {
            max_batch_seqs: self.max_batch_size.max(1) as usize,
            ..ExecutorCapabilities::GREEDY_ONLY
        }
    }

    fn sequences_finished(&mut self, seq_ids: &[SeqId]) {
        for &sid in seq_ids {
            self.slots.release(sid, |id| unsafe {
                symbols::tinyllm_free_sequence(self.handle, id)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_config_caps_admission_and_batch_to_backend() {
        // 回归：过载时准入必须先于 batch 组层生效（429 而非 500）。
        let mut config = EngineConfig {
            max_num_seqs: 256,
            max_batch_size: 32,
            ..EngineConfig::default()
        };
        clamp_config(&mut config, 8);
        assert_eq!(config.max_num_seqs, 8);
        assert_eq!(config.max_batch_size, 8);
    }

    #[test]
    fn clamp_config_keeps_config_below_backend() {
        let mut config = EngineConfig {
            max_num_seqs: 4,
            max_batch_size: 2,
            ..EngineConfig::default()
        };
        clamp_config(&mut config, 8);
        assert_eq!(config.max_num_seqs, 4);
        assert_eq!(config.max_batch_size, 2);
    }

    #[test]
    fn test_alloc_tokens_for_capacity_formula() {
        // B15 回归：分配容量 = (context_len + decode_reserve).max(64)。
        // 这是 decode 越界检查的容量来源——锁定契约，防止公式再次漂移。
        // 注：下限 64 仅在 context+reserve < 64 时生效（旧版测试曾误断言
        // 小 context 恒等于 64，与公式矛盾——该门控测试长期未在 CI 执行）。
        let reserve = DEFAULT_DECODE_RESERVE;
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(0, reserve), reserve);
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(10, reserve), 10 + reserve);
        assert_eq!(
            TinyLlmExecutor::alloc_tokens_for(100, reserve),
            100 + reserve
        );
        assert_eq!(
            TinyLlmExecutor::alloc_tokens_for(2048, reserve),
            2048 + reserve
        );
        // 预留可配置：不同 reserve 值按同一公式生效
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(100, 1024), 1124);
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(100, 0), 100);
        // 下限 64 生效的边界
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(10, 0), 64);
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(0, 0), 64);
        assert_eq!(TinyLlmExecutor::alloc_tokens_for(64, i32::MAX), i32::MAX);
    }

    #[test]
    fn backend_ids_are_unique_until_successful_release() {
        let mut slots = SequenceSlots::default();
        let high = (1 << 32) + 7;
        let first = slots.get_or_allocate(7, 64, |_| 0).unwrap();
        let second = slots.get_or_allocate(high, 96, |_| 0).unwrap();
        assert_ne!(first, second);
        assert_eq!(
            slots
                .get_or_allocate(high, 128, |_| unreachable!())
                .unwrap(),
            second
        );
        assert_eq!(slots.active[&high].capacity, 96);

        slots.release(7, |_| -1);
        assert_eq!(slots.active[&7].id, first);
        slots.release(7, |id| {
            assert_eq!(id, first);
            0
        });
        slots.release(7, |_| unreachable!());
        assert!(slots.get_or_allocate(8, 64, |_| -1).is_err());
        assert!(!slots.active.contains_key(&8));
        for sid in (u64::MAX - 128)..u64::MAX {
            assert_eq!(slots.get_or_allocate(sid, 64, |_| 0).unwrap(), first);
            slots.release(sid, |_| 0);
        }
        assert_eq!(slots.active[&high].id, second);
    }

    #[test]
    fn test_decode_budget_overrun_condition() {
        let allocated = HashMap::from([
            (
                0,
                Allocation {
                    id: 0,
                    capacity: 64,
                },
            ),
            (
                1 << 32,
                Allocation {
                    id: 1,
                    capacity: 64,
                },
            ),
        ]);
        let batch = ExecutionBatch {
            seq_ids: vec![0, 1 << 32],
            is_prefill: vec![false, false],
            input_tokens: vec![37, 38],
            positions: vec![63, 64],
            context_lens: vec![64, 65],
            seq_lens: vec![1, 1],
            block_tables: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7, 8]],
        };
        assert_eq!(
            viable_rows(&batch, false, 2, &allocated).unwrap(),
            [true, false]
        );
        assert_eq!(
            viable_rows(&batch, true, 2, &allocated).unwrap(),
            [true, true]
        );
    }

    #[test]
    fn invalid_decode_excludes_only_its_own_row() {
        let mut batch = ExecutionBatch {
            seq_ids: vec![1, 2],
            is_prefill: vec![false, true],
            input_tokens: vec![67, 68, 42],
            positions: vec![1, 2, 0],
            context_lens: vec![3, 1],
            seq_lens: vec![2, 1],
            block_tables: vec![vec![5], vec![7]],
        };
        for paged in [true, false] {
            assert_eq!(
                viable_rows(&batch, paged, 2, &HashMap::new()).unwrap(),
                [false, true]
            );
        }
        batch.context_lens.pop();
        assert!(viable_rows(&batch, true, 2, &HashMap::new()).is_err());
    }

    #[test]
    fn test_env_i32_or_fallback() {
        // 缺失键回退默认；不设置非法值避免污染其他测试的环境。
        assert_eq!(env_i32_or("PAGED_SERVING_TEST_UNSET_KEY_XYZ", 42), 42);
    }
}
