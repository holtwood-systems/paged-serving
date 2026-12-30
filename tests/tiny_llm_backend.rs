//! tiny-llm 真实后端接入的端到端测试（里程碑 4）。
//!
//! 门控：
//! - 编译期：`cargo test --features tiny-llm`（启用 C ABI 符号与适配器）
//! - 链接期：`TINY_LLM_DIR` 指向 tiny-llm 构建目录（build.rs）
//! - 运行期：`TINY_LLM_MODEL` 指向真实 GGUF 模型
//! - 启用 feature 后缺少模型直接失败，不将未执行记为通过
//!
//! 使用 paged-serving 自带的 SimpleTokenizer（词表语义与 Qwen 不同），
//! 本测试验证的是**接入流程正确性**（引擎驱动、KV 生命周期、资源守恒、
//! 能力声明），而非文本质量；文本质量验证需接入与模型词表一致的 tokenizer。
//!
//! 使用 `--test-threads=1` 串行执行本目标，避免测试同时加载模型。
//! 每个测试复用自己的后端实例；能力检查与两波请求合并验证实例复用。
//! 策略 1/2 分别执行：连续 KV 满容量复用能识别漏释放，分页 KV 还需独立登记检查。

#![cfg(feature = "tiny-llm")]

use paged_serving::gpu_executor::ExecutorCapabilities;
use paged_serving::test_utils::create_test_config;
use paged_serving::{
    BlockIdx, CancellationReason, CompletedRequest, EngineConfig, EngineError, ExecutionBatch,
    ExecutionOutput, GPUExecutorTrait, GenerationParams, InferenceEngine, RequestId, Scheduler,
    SeqId, SimpleTokenizer, TinyLlmExecutor, TokenId,
};

fn model_path() -> String {
    std::env::var("TINY_LLM_MODEL").expect("真实后端测试必须设置 TINY_LLM_MODEL")
}

fn submit_full_batch(engine: &mut InferenceEngine, max_tokens: u32) -> Vec<RequestId> {
    (0..4)
        .map(|i| {
            engine
                .submit_request(
                    &format!("prompt {i}"),
                    GenerationParams {
                        max_tokens,
                        ..GenerationParams::default()
                    },
                )
                .unwrap()
                .0
        })
        .collect()
}

fn assert_idle(engine: &InferenceEngine) {
    assert!(!engine.has_pending_work(), "终态排出后不应残留待处理请求");
    let metrics = engine.get_metrics();
    assert_eq!(metrics.active_sequences, 0);
    assert_eq!(metrics.memory_utilization, 0.0, "逻辑 KV 必须精确归零");
}

fn cancel_full_batch(engine: &mut InferenceEngine, steps: usize) {
    let mut request_ids = submit_full_batch(engine, 32);
    for _ in 0..steps {
        assert!(engine.step().unwrap().is_empty(), "取消前不得提前终止");
        assert_eq!(engine.get_metrics().active_sequences, 4);
    }
    for &id in &request_ids {
        assert!(engine.cancel_request(id));
        assert!(!engine.cancel_request(id), "同一请求不能重复取消");
    }

    let events = engine.step_events().unwrap();
    assert!(events.chunks.is_empty(), "取消不应冲刷剩余文本");
    assert_eq!(events.completed.len(), 4);
    for c in &events.completed {
        assert!(!c.success);
        assert_eq!(c.cancellation, Some(CancellationReason::ClientDisconnected));
        assert_eq!(c.finish_reason, None);
        assert_eq!(
            c.output_tokens.len(),
            steps,
            "必须实际执行过 prefill/decode"
        );
    }
    request_ids.sort_unstable();
    let mut completed_ids: Vec<_> = events.completed.iter().map(|c| c.request_id).collect();
    completed_ids.sort_unstable();
    assert_eq!(completed_ids, request_ids, "每个请求终态必须恰好排出一次");
    assert_idle(engine);
    assert!(engine.step_events().unwrap().completed.is_empty());
}

fn run_reuse_probe(engine: &mut InferenceEngine) -> Vec<CompletedRequest> {
    let mut request_ids = submit_full_batch(engine, 4);
    let completed = engine.run();
    assert_eq!(completed.len(), 4);
    request_ids.sort_unstable();
    let mut completed_ids: Vec<_> = completed.iter().map(|c| c.request_id).collect();
    completed_ids.sort_unstable();
    assert_eq!(completed_ids, request_ids);
    assert_idle(engine);
    completed
}

fn lifecycle_config() -> EngineConfig {
    let mut config = create_test_config();
    config.max_num_blocks = 256;
    config.max_model_len = 256;
    config.max_total_tokens = 1024;
    config.max_batch_size = 4;
    config.max_num_seqs = 4;
    config
}

fn lifecycle_engine(config: EngineConfig, executor: Box<dyn GPUExecutorTrait>) -> InferenceEngine {
    InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        Scheduler::new(config),
        executor,
    )
    .unwrap()
}

// 刻意使用 trait 的空 sequences_finished：保留真实计算，只拦截释放通知。
struct WithheldRelease(TinyLlmExecutor);

impl GPUExecutorTrait for WithheldRelease {
    fn execute(&mut self, batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        self.0.execute(batch)
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        self.0.capabilities()
    }
}

#[test]
fn tiny_llm_backend_colliding_ids_keep_independent_kv() {
    fn step(executor: &mut TinyLlmExecutor, batch: ExecutionBatch) -> Vec<TokenId> {
        let output = executor.execute(&batch).unwrap();
        assert_eq!(output.seq_ids, batch.seq_ids, "序列丢失或输出归属错误");
        assert_eq!(output.next_tokens.len(), batch.num_sequences());
        output.next_tokens
    }

    fn prefill(
        executor: &mut TinyLlmExecutor,
        rows: &[(SeqId, BlockIdx, &[TokenId])],
    ) -> Vec<TokenId> {
        let mut batch = ExecutionBatch::default();
        for &(sid, block, prompt) in rows {
            let len = prompt.len() as u32;
            batch.seq_ids.push(sid);
            batch.input_tokens.extend_from_slice(prompt);
            batch.positions.extend(0..len);
            batch.seq_lens.push(len);
            batch.context_lens.push(len);
            batch.is_prefill.push(true);
            batch.block_tables.push(vec![block]);
        }
        step(executor, batch)
    }

    fn trace(executor: &mut TinyLlmExecutor, survivor: SeqId, peer: Option<SeqId>) -> Vec<TokenId> {
        let prompt: &[TokenId] = &[11, 23, 37];
        let mut rows = vec![(survivor, 0, prompt)];
        if let Some(other) = peer {
            rows.push((other, 1, &[41, 43, 47, 53, 59]));
        }
        let mut tokens = vec![prefill(executor, &rows)[0]];
        if let Some(other) = peer {
            executor.sequences_finished(&[other]);
            // 新请求复用刚释放的物理块。存活行仍须保留自己的 KV 和位置。
            let replacement = (2 << 32) | 7;
            prefill(executor, &[(replacement, 1, &[67, 71])]);
            executor.sequences_finished(&[replacement]);
        }
        for position in prompt.len() as u32..prompt.len() as u32 + 4 {
            let batch = ExecutionBatch {
                seq_ids: vec![survivor],
                input_tokens: vec![*tokens.last().unwrap()],
                positions: vec![position],
                seq_lens: vec![1],
                context_lens: vec![position + 1],
                is_prefill: vec![false],
                block_tables: vec![vec![0]],
            };
            tokens.extend(step(executor, batch));
        }
        executor.sequences_finished(&[survivor]);
        tokens
    }

    let mut executor = TinyLlmExecutor::new(&model_path(), lifecycle_config()).unwrap();
    let low = 7;
    let high = (1 << 32) | low;
    for (survivor, peer) in [(low, high), (high, low)] {
        let isolated = trace(&mut executor, survivor, None);
        let paired = trace(&mut executor, survivor, Some(peer));
        assert_eq!(paired, isolated, "释放 {peer} 后序列 {survivor} 的结果改变");
    }
}

#[test]
fn tiny_llm_backend_end_to_end() {
    let path = model_path();

    let mut config = create_test_config();
    config.max_num_blocks = 256;
    config.max_model_len = 256; // 与 tiny-llm KV 预留（context+512）匹配
    config.max_total_tokens = 1024;

    let executor = TinyLlmExecutor::new(&path, config.clone()).expect("tinyllm_load failed");
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        Scheduler::new(config),
        Box::new(executor),
    )
    .unwrap();

    // 能力声明：非 greedy 参数应在 submit 阶段被诚实拒绝
    let params = GenerationParams {
        max_tokens: 4,
        temperature: 0.8,
        ..GenerationParams::default()
    };
    let err = engine.submit_request("sampling", params).unwrap_err();
    assert!(matches!(err, EngineError::UnsupportedGenerationMode(_)));

    // 并发提交 3 个请求（greedy），驱动到全部完成
    for i in 0..3 {
        let params = GenerationParams {
            max_tokens: 4,
            ..GenerationParams::default()
        };
        engine
            .submit_request(&format!("prompt {}", i), params)
            .unwrap();
    }

    let completed = engine.run();
    assert_eq!(completed.len(), 3, "全部请求应完成");
    for c in &completed {
        assert!(c.success, "request {} failed: {:?}", c.request_id, c.error);
    }

    // 资源守恒：全部完成后 KV 归还
    let util = engine.memory_utilization();
    assert_eq!(util, 0.0, "tiny-llm 逻辑 KV 未归还");

    let m = engine.get_metrics();
    assert_eq!(m.completed_requests, 3);
    assert_eq!(m.failed_requests, 0);

    // 第二波请求：复用同一后端实例，验证 `sequences_finished` 释放物理 KV 后
    // 没有 slot 泄漏（再跑 3 个也应全部成功）。
    for i in 3..6 {
        let params = GenerationParams {
            max_tokens: 4,
            ..GenerationParams::default()
        };
        engine
            .submit_request(&format!("prompt {}", i), params)
            .unwrap();
    }

    let completed2 = engine.run();
    assert_eq!(completed2.len(), 3, "第二波全部请求应完成");
    for c in &completed2 {
        assert!(
            c.success,
            "第二波 request {} failed: {:?}",
            c.request_id, c.error
        );
    }

    let util2 = engine.memory_utilization();
    assert_eq!(util2, 0.0, "第二波后 tiny-llm 逻辑 KV 未归还");

    let m2 = engine.get_metrics();
    assert_eq!(m2.completed_requests, 6);
    assert_eq!(m2.failed_requests, 0);
}

/// B15 回归：decode 越过 KV 容量上限时，请求必须携带清晰的越界错误失败
/// （而非后端 rc 神秘报错或挂起）。ABI v3 起两条路径的容量权威不同：
/// 策略 1（分页）由共享 block pool 承载——块耗尽时调度器报
/// "Failed to allocate KV block"；策略 2（连续）由每序列 allocate
/// 预留（context + decode_reserve，默认 512）承载——越界序列被排除出
/// 本步 FFI，由引擎按逐序列失败归因。
///
/// 触发方式：短 prompt + 大 max_tokens，总长度在 submit 校验上限内，
/// 但解码步数越过该策略的容量上限。
#[test]
fn tiny_llm_backend_decode_overrun_reports_clear_error() {
    let path = model_path();
    let contiguous = std::env::var("PAGED_SERVING_TINY_LLM_STRATEGY").as_deref() == Ok("2");

    let mut config = create_test_config();
    // 策略 1 把共享块池压到 8 块（128 token）：decode 增长必在 ~120 token
    // 处耗尽。策略 2 给足调度侧块池（512+ token 不挤占），让后端连续 KV 的
    // decode_reserve=512 默认预留成为真实上限。
    config.max_num_blocks = if contiguous { 256 } else { 8 };
    config.max_model_len = 1024;
    config.max_total_tokens = 1024;
    config.max_batch_size = 4;
    config.max_num_seqs = 4;

    let executor = TinyLlmExecutor::new(&path, config.clone()).expect("tinyllm_load failed");
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        Scheduler::new(config),
        Box::new(executor),
    )
    .unwrap();

    // 短 prompt + 远超容量上限的 max_tokens（1 + 900 <= max_model_len）
    let params = GenerationParams {
        max_tokens: 900,
        ..GenerationParams::default()
    };
    engine.submit_request("hi", params).unwrap();

    let completed = engine.run();
    assert_eq!(completed.len(), 1, "请求应到达终态而非挂起");
    let c = &completed[0];
    assert!(!c.success, "越界请求应失败");
    let err = c.error.as_ref().expect("失败请求应有错误信息");
    if contiguous {
        assert!(
            err.contains("per-sequence failure"),
            "策略 2 越界应归因逐序列失败，实际: {err}"
        );
    } else {
        assert!(
            err.contains("KV block"),
            "策略 1 块池耗尽应返回清晰错误，实际: {err}"
        );
    }

    // 资源守恒：失败后 KV 也应归还
    let util = engine.memory_utilization();
    assert_eq!(util, 0.0, "失败后 tiny-llm 逻辑 KV 未归还");

    let m = engine.get_metrics();
    assert_eq!(m.completed_requests, 0);
    assert_eq!(m.failed_requests, 1);

    for c in run_reuse_probe(&mut engine) {
        assert!(c.success, "越界之后无法复用后端: {:?}", c.error);
        assert_eq!(c.cancellation, None);
    }
    let metrics = engine.get_metrics();
    assert_eq!(metrics.completed_requests, 4);
    assert_eq!(metrics.failed_requests, 1);
    assert_eq!(metrics.cancelled_requests, 0);
    eprintln!("越界终态后，同一后端的四请求复用成功");
}

#[test]
fn tiny_llm_backend_cancelled_batches_reuse_same_backend() {
    let config = lifecycle_config();
    let executor = TinyLlmExecutor::new(&model_path(), config.clone()).unwrap();
    let mut engine = lifecycle_engine(config, Box::new(executor));

    for steps in [1, 2] {
        cancel_full_batch(&mut engine, steps);
        for c in run_reuse_probe(&mut engine) {
            assert!(c.success, "取消后无法复用后端: {:?}", c.error);
            assert_eq!(c.cancellation, None);
        }
        let metrics = engine.get_metrics();
        assert_eq!(metrics.cancelled_requests, steps as u64 * 4);
        assert_eq!(metrics.completed_requests, steps as u64 * 4);
        assert_eq!(metrics.failed_requests, 0);
        eprintln!("执行 {steps} 步后取消四请求，同一后端四请求复用成功: {metrics:?}");
    }
    assert_eq!(engine.get_metrics().total_requests, 16);
}

#[test]
fn tiny_llm_backend_withheld_release_control_distinguishes_strategies() {
    let config = lifecycle_config();
    let executor = TinyLlmExecutor::new(&model_path(), config.clone()).unwrap();
    let mut engine = lifecycle_engine(config, Box::new(WithheldRelease(executor)));
    cancel_full_batch(&mut engine, 2);

    let completed = run_reuse_probe(&mut engine);
    let contiguous = std::env::var("PAGED_SERVING_TINY_LLM_STRATEGY").as_deref() == Ok("2");
    for c in &completed {
        assert_eq!(c.cancellation, None);
        if contiguous {
            assert!(!c.success, "连续 KV 缺释放通知时必须识别槽位耗尽");
            let err = c.error.as_ref().expect("耗尽必须报告错误");
            // ABI v3：分配失败的序列经 viable 排除出 FFI 调用，
            // 由引擎按 "调度集合 − 输出集合" 归因逐序列失败。
            assert!(err.contains("per-sequence failure"), "非预期错误: {err}");
        } else {
            assert!(c.success, "分页 KV 没有此连续槽位限制: {:?}", c.error);
        }
    }
    let metrics = engine.get_metrics();
    assert_eq!(metrics.cancelled_requests, 4);
    assert_eq!(metrics.failed_requests, if contiguous { 4 } else { 0 });
    assert_eq!(metrics.completed_requests, if contiguous { 0 } else { 4 });
    eprintln!("拦截释放通知对照: contiguous={contiguous}, {metrics:?}");
    eprintln!("探针终态: {completed:?}");
}
