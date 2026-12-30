use super::*;
use crate::config::{TokenizerConfig, TokenizerKind};
use crate::error::EngineError;
use crate::gpu_executor::ExecutorCapabilities;
use crate::test_utils::{
    create_test_config, test_params, write_test_tokenizer_json, AlwaysFailExecutor,
    ConstantTokenExecutor, SequenceExecutor,
};
use crate::tokenizer::SimpleTokenizer;
use crate::types::{ExecutionBatch, ExecutionOutput, SeqId, TokenId};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// 记录 `sequences_finished` 收到的 seq id；可配置 execute 失败与否。
struct RecordingExecutor {
    fail: bool,
    finished: Arc<Mutex<Vec<SeqId>>>,
}

impl RecordingExecutor {
    fn new(fail: bool) -> (Self, Arc<Mutex<Vec<SeqId>>>) {
        let finished = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                fail,
                finished: finished.clone(),
            },
            finished,
        )
    }
}

impl GPUExecutorTrait for RecordingExecutor {
    fn execute(&mut self, batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        if self.fail {
            return Err(EngineError::KernelLaunchFailed(
                "recorded executor failure".to_string(),
            ));
        }
        Ok(ExecutionOutput {
            next_tokens: vec![123; batch.seq_ids.len()],
            seq_ids: batch.seq_ids.clone(),
            logprobs: Vec::new(),
        })
    }

    fn sequences_finished(&mut self, seq_ids: &[SeqId]) {
        self.finished.lock().unwrap().extend_from_slice(seq_ids);
    }
}

struct TimeoutThenSuccessExecutor {
    attempts: u32,
}

impl GPUExecutorTrait for TimeoutThenSuccessExecutor {
    fn execute(&mut self, batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        if self.attempts == 0 {
            self.attempts += 1;
            Err(EngineError::GpuTimeout)
        } else {
            Ok(ExecutionOutput {
                next_tokens: vec![123; batch.seq_ids.len()],
                seq_ids: batch.seq_ids.clone(),
                logprobs: Vec::new(),
            })
        }
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        // 确定性测试后端：超时后重放安全，允许重试。
        ExecutorCapabilities {
            sampling: false,
            retry_safe: true,
            ..ExecutorCapabilities::GREEDY_ONLY
        }
    }
}

struct AlwaysTimeoutExecutor;

impl GPUExecutorTrait for AlwaysTimeoutExecutor {
    fn execute(&mut self, _batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        Err(EngineError::GpuTimeout)
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        // 保持 retry_safe=true，以便保留"重试耗尽后失败"的既有测试。
        ExecutorCapabilities {
            sampling: false,
            retry_safe: true,
            ..ExecutorCapabilities::GREEDY_ONLY
        }
    }
}

/// 逐序列失败后端：模拟 ABI v3 seq_status——输出中故意漏掉一个 seq_id，
/// 引擎必须把"调度集合 − 输出集合"判为逐序列失败而非株连整批。
struct PartialFailExecutor {
    /// 要从输出中剔除的 seq_id（模拟后端标记该序列失败）。
    drop_seq: SeqId,
}

impl GPUExecutorTrait for PartialFailExecutor {
    fn execute(&mut self, batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        let keep: Vec<usize> = (0..batch.seq_ids.len())
            .filter(|&i| batch.seq_ids[i] != self.drop_seq)
            .collect();
        Ok(ExecutionOutput {
            next_tokens: keep.iter().map(|_| 123u32).collect(),
            seq_ids: keep.iter().map(|&i| batch.seq_ids[i]).collect(),
            logprobs: Vec::new(),
        })
    }
}

/// 非幂等超时后端：即使有重试预算也绝不重放同一 batch。
struct NonRetrySafeTimeoutExecutor {
    attempts: Arc<Mutex<u32>>,
}

impl NonRetrySafeTimeoutExecutor {
    fn new() -> (Self, Arc<Mutex<u32>>) {
        let attempts = Arc::new(Mutex::new(0));
        (
            Self {
                attempts: attempts.clone(),
            },
            attempts,
        )
    }
}

impl GPUExecutorTrait for NonRetrySafeTimeoutExecutor {
    fn execute(&mut self, _batch: &ExecutionBatch) -> Result<ExecutionOutput, EngineError> {
        *self.attempts.lock().unwrap() += 1;
        Err(EngineError::GpuTimeout)
    }

    fn capabilities(&self) -> ExecutorCapabilities {
        ExecutorCapabilities {
            sampling: false,
            retry_safe: false,
            ..ExecutorCapabilities::GREEDY_ONLY
        }
    }
}

#[test]
fn test_engine_creation() {
    let config = create_test_config();
    let engine = InferenceEngine::new(config);

    assert!(engine.is_ok());
}

#[test]
fn test_engine_creation_fails_when_huggingface_tokenizer_file_is_missing() {
    let config = EngineConfig {
        tokenizer: TokenizerConfig {
            kind: TokenizerKind::HuggingFace,
            path: Some("/tmp/does-not-exist-tokenizer.json".into()),
        },
        ..create_test_config()
    };

    let engine = InferenceEngine::new(config);
    assert!(matches!(engine, Err(EngineError::Tokenization(_))));
}

#[test]
fn test_submit_request_uses_configured_huggingface_tokenizer() {
    let path = write_test_tokenizer_json();
    let config = EngineConfig {
        max_model_len: 6,
        tokenizer: TokenizerConfig {
            kind: TokenizerKind::HuggingFace,
            path: Some(path.clone()),
        },
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    let result = engine.submit_request(
        "hello world",
        GenerationParams {
            max_tokens: 1,
            ..GenerationParams::default()
        },
    );

    assert!(
        result.is_ok(),
        "configured HuggingFace tokenizer should be used"
    );

    let _ = fs::remove_file(path);
}

#[test]
fn test_cancel_request_stops_generation_and_surfaces_typed_cancellation() {
    let mut engine = InferenceEngine::new(create_test_config()).unwrap();
    let (request_id, _) = engine
        .submit_request(
            "Hello world",
            GenerationParams {
                max_tokens: 50,
                ..GenerationParams::default()
            },
        )
        .unwrap();

    // 推进一步让请求进入 decode
    engine.step().unwrap();
    assert!(engine.has_pending_work());

    assert!(engine.cancel_request(request_id));

    // 即使没有其他工作，run 也必须排出取消产生的失败终态
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert!(completed[0]
        .error
        .as_deref()
        .unwrap_or("")
        .contains("cancelled"));
    assert!(!engine.has_pending_work());

    assert!(!engine.cancel_request(999));
}

#[test]
fn test_submit_request() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 10,
        ..GenerationParams::default()
    };

    let result = engine.submit_request("Hello", params);
    assert!(result.is_ok());
    assert!(engine.has_pending_work());
}

#[test]
fn test_submit_request_rejects_non_greedy_params_on_greedy_only_backend() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    // temperature != 0.0：CPU 参考后端没有实现采样，必须诚实失败
    let sampled = GenerationParams {
        max_tokens: 10,
        temperature: 1.0,
        top_p: 1.0,
        stop: Vec::new(),
        logprobs: None,
        priority: 0,
    };
    let result = engine.submit_request("Hello", sampled);
    assert!(
        matches!(result, Err(EngineError::UnsupportedGenerationMode(_))),
        "non-zero temperature must be rejected, got {result:?}"
    );

    // top_p != 1.0：同样拒绝（即使 temperature == 0.0）
    let top_p = GenerationParams {
        max_tokens: 10,
        temperature: 0.0,
        top_p: 0.9,
        stop: Vec::new(),
        logprobs: None,
        priority: 0,
    };
    let result = engine.submit_request("Hello", top_p);
    assert!(
        matches!(result, Err(EngineError::UnsupportedGenerationMode(_))),
        "top_p != 1.0 must be rejected, got {result:?}"
    );

    // greedy 组合仍然接受
    let greedy = GenerationParams {
        max_tokens: 10,
        temperature: 0.0,
        top_p: 1.0,
        stop: Vec::new(),
        logprobs: None,
        priority: 0,
    };
    assert!(engine.submit_request("Hello", greedy).is_ok());
}

#[test]
fn test_submit_empty_request() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams::default();
    let result = engine.submit_request("", params);

    assert!(result.is_err());
}

#[test]
fn test_submit_invalid_params() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 0,
        ..GenerationParams::default()
    };

    let result = engine.submit_request("Hello", params);
    assert!(result.is_err());
}

#[test]
fn test_submit_request_rejects_total_length_over_limit() {
    let config = EngineConfig {
        max_model_len: 8,
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 4,
        ..GenerationParams::default()
    };

    let result = engine.submit_request("Hello", params);
    assert!(matches!(result, Err(EngineError::TotalLengthTooLong(_, 8))));
}

#[test]
fn test_submit_request_allows_total_length_at_limit() {
    let config = EngineConfig {
        max_model_len: 11,
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 4,
        ..GenerationParams::default()
    };

    let result = engine.submit_request("Hello", params);
    assert!(result.is_ok());
}

#[test]
fn test_submit_request_rejects_prompt_too_long_before_generation_check() {
    let config = EngineConfig {
        max_model_len: 3,
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    let result = engine.submit_request("Hello", GenerationParams::default());
    assert!(matches!(result, Err(EngineError::InputTooLong(_, 3))));
}

#[test]
fn test_step() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 5,
        ..GenerationParams::default()
    };

    engine.submit_request("Hi", params).unwrap();

    let mut completed = Vec::new();
    for _ in 0..10 {
        completed.extend(engine.step().unwrap());
    }

    assert_eq!(
        completed.len(),
        1,
        "request should complete within 10 steps"
    );
    assert!(completed[0].success);
    assert!(!engine.has_pending_work());
}

#[test]
fn test_completed_request_preserves_input_text() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].input_text.as_deref(), Some("Hello"));
}

#[test]
fn test_run_to_completion() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 3,
        ..GenerationParams::default()
    };

    engine.submit_request("Test", params).unwrap();

    let completed = engine.run();
    assert_eq!(completed.len(), 1, "the submitted request must complete");
    assert!(completed[0].success);
    assert!(!engine.has_pending_work());
}

#[test]
fn test_run_oversized_prompt_fails_not_stranded() {
    // B12 回归：所需 KV 块数超过内存水位线的长 prompt 会被调度器
    // 立即失败并排出——run() 必须返回该请求的失败终态，而不是遗留
    // 在 pending（调用方拿不到结果）。
    // 1000 字符 → 1002 tokens（BOS/EOS）→ ceil(1002/16)=63 块
    // > floor(64*0.9)=57 水位线，永久不可调度。
    let config = EngineConfig {
        max_num_blocks: 64,
        max_total_tokens: 1024,
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    engine
        .submit_request(
            &"a".repeat(1000),
            GenerationParams {
                max_tokens: 4,
                ..GenerationParams::default()
            },
        )
        .unwrap();

    let completed = engine.run();
    assert_eq!(completed.len(), 1, "请求不能被遗留，必须返回失败终态");
    assert!(!completed[0].success, "超预算请求应失败");
    let err = completed[0].error.as_ref().expect("失败请求应有错误信息");
    assert!(
        err.contains("watermark"),
        "错误应说明水位线限制，实际: {err}"
    );
    assert!(!engine.has_pending_work(), "run() 后不应残留 pending");
}

#[test]
fn test_multiple_requests() {
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let params = GenerationParams {
        max_tokens: 2,
        ..GenerationParams::default()
    };

    for i in 0..3 {
        engine
            .submit_request(&format!("Request {}", i), params.clone())
            .unwrap();
    }

    let completed = engine.run();
    assert_eq!(completed.len(), 3, "all three requests must complete");
    assert!(completed.iter().all(|c| c.success));
    assert!(!engine.has_pending_work());
}

#[test]
fn test_executor_failure_marks_request_failed_and_clears_pending_work() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(AlwaysFailExecutor),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();

    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert!(completed[0].error.is_some());
    assert!(!engine.has_pending_work());
}

#[test]
fn test_partial_batch_failure_only_fails_dropped_sequence() {
    // ABI v3：执行器只返回成功序列。seq 2（第二个请求）被模拟为后端
    // 逐序列失败，seq 1 必须不受影响地正常完成。
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(PartialFailExecutor { drop_seq: 2 }),
    )
    .unwrap();

    let (req_ok, _) = engine.submit_request("Hello", test_params(2)).unwrap();
    let (req_bad, _) = engine.submit_request("World", test_params(2)).unwrap();

    let completed = engine.run();

    let ok = completed.iter().find(|r| r.request_id == req_ok).unwrap();
    let bad = completed.iter().find(|r| r.request_id == req_bad).unwrap();
    assert!(ok.success, "unaffected sequence must complete normally");
    assert_eq!(ok.output_tokens.len(), 2);
    assert!(!bad.success, "dropped sequence must be marked failed");
    assert!(!engine.has_pending_work());
}

#[test]
fn test_executor_failure_updates_failure_metrics() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(AlwaysFailExecutor),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let _ = engine.run();

    let metrics = engine.get_metrics();
    assert_eq!(metrics.failed_requests, 1);
    assert_eq!(metrics.completed_requests, 0);
}

#[test]
fn test_sequences_finished_called_on_normal_completion() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let (executor, finished) = RecordingExecutor::new(false);
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(executor),
    )
    .unwrap();

    engine
        .submit_request(
            "Hello",
            GenerationParams {
                max_tokens: 1,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(completed[0].success);
    assert_eq!(
        *finished.lock().unwrap(),
        vec![1],
        "normal completion must notify backend of the finished sequence"
    );
}

#[test]
fn test_sequences_finished_called_on_execution_failure() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let (executor, finished) = RecordingExecutor::new(true);
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(executor),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert_eq!(
        *finished.lock().unwrap(),
        vec![1],
        "execution failure must also notify backend to release KV"
    );
}

#[test]
fn test_sequences_finished_called_on_cancel() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let (executor, finished) = RecordingExecutor::new(false);
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(executor),
    )
    .unwrap();

    let (request_id, _) = engine
        .submit_request(
            "Hello",
            GenerationParams {
                max_tokens: 50,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    engine.step().unwrap(); // 进入 decode
    assert!(engine.cancel_request(request_id));

    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert_eq!(
        completed[0].cancellation,
        Some(crate::CancellationReason::ClientDisconnected)
    );
    assert_eq!(engine.get_metrics().cancelled_requests, 1);
    assert_eq!(engine.get_metrics().failed_requests, 0);
    assert_eq!(
        *finished.lock().unwrap(),
        vec![1],
        "cancel must also notify backend to release KV"
    );
}

#[test]
fn test_terminal_metrics_use_state_not_error_text() {
    use crate::CancellationReason;

    let config = create_test_config();
    let (executor, finished) = RecordingExecutor::new(false);
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        Scheduler::new(config),
        Box::new(executor),
    )
    .unwrap();
    let (success, _) = engine.submit_request("success", test_params(1)).unwrap();
    let (client, _) = engine.submit_request("client", test_params(4)).unwrap();
    let (shutdown, _) = engine.submit_request("shutdown", test_params(4)).unwrap();
    let (failed, _) = engine.submit_request("failed", test_params(4)).unwrap();
    assert!(engine.cancel_request(client));
    assert!(engine.cancel_request_with_reason(shutdown, CancellationReason::ServerShutdown));
    // 同样的文案仍是 Failed，不能被字符串前缀误判为取消。
    assert!(engine.fail_request(failed, "request cancelled: backend failure"));
    let completed = engine.run();
    assert_eq!(completed.len(), 4);
    assert!(
        completed
            .iter()
            .find(|r| r.request_id == success)
            .unwrap()
            .success
    );
    assert_eq!(
        completed
            .iter()
            .find(|r| r.request_id == shutdown)
            .unwrap()
            .cancellation,
        Some(CancellationReason::ServerShutdown)
    );
    assert!(completed
        .iter()
        .find(|r| r.request_id == failed)
        .unwrap()
        .cancellation
        .is_none());
    let metrics = engine.get_metrics();
    assert_eq!(metrics.total_requests, 4);
    assert_eq!(metrics.completed_requests, 1);
    assert_eq!(metrics.failed_requests, 1);
    assert_eq!(metrics.cancelled_requests, 2);
    assert_eq!(metrics.total_tokens_generated, 1);
    assert_eq!(metrics.active_sequences, 0);
    assert_eq!(metrics.memory_utilization, 0.0);
    assert!(engine.run().is_empty());
    assert!(!engine.cancel_request(client));
    let mut ids = finished.lock().unwrap().clone();
    ids.sort_unstable();
    assert_eq!(
        ids,
        vec![1, 2, 3, 4],
        "all terminal resources released exactly once"
    );
    assert_eq!(engine.get_metrics().cancelled_requests, 2);
}

#[test]
fn test_gpu_timeout_retries_once_then_succeeds() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(TimeoutThenSuccessExecutor { attempts: 0 }),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(completed[0].success);
    assert!(completed[0].error.is_none());

    let metrics = engine.get_metrics();
    assert_eq!(metrics.failed_requests, 0);
    assert_eq!(metrics.completed_requests, 1);
}

#[test]
fn test_streaming_chunks_concat_equals_final_output() {
    // PSERV-102 核心性质：所有流式片段拼接 == 最终一次性 decode 文本
    let config = create_test_config();
    let mut engine = InferenceEngine::new(config).unwrap();

    let (request_id, _) = engine
        .submit_request(
            "Hello stream",
            GenerationParams {
                max_tokens: 8,
                ..GenerationParams::default()
            },
        )
        .unwrap();

    let mut streamed = String::new();
    let mut final_text = None;
    while engine.has_pending_work() {
        let events = engine.step_events().unwrap();
        for (rid, chunk, _logprobs) in &events.chunks {
            assert_eq!(*rid, request_id);
            streamed.push_str(chunk);
        }
        for completed in events.completed {
            assert_eq!(completed.request_id, request_id);
            assert!(completed.success);
            final_text = Some(completed.output_text);
        }
    }

    assert_eq!(streamed, final_text.expect("request must complete"));
    assert!(!streamed.is_empty());
    assert_eq!(
        engine.num_live_decoders(),
        0,
        "decoder state must be dropped on completion"
    );
}

#[test]
fn test_decoder_state_cleaned_up_on_cancel_and_failure() {
    // 取消路径：decoder 与 KV 资源一并清理
    let mut engine = InferenceEngine::new(create_test_config()).unwrap();
    let (request_id, _) = engine
        .submit_request(
            "cancel me",
            GenerationParams {
                max_tokens: 50,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    engine.step().unwrap();
    assert_eq!(engine.num_live_decoders(), 1);

    assert!(engine.cancel_request(request_id));
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert_eq!(engine.num_live_decoders(), 0);

    // 后端失败路径：decoder 同样被清理
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(AlwaysFailExecutor),
    )
    .unwrap();
    engine
        .submit_request("fail me", GenerationParams::default())
        .unwrap();
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert_eq!(engine.num_live_decoders(), 0);
}

/// push 阶段解码失败的 tokenizer：引擎必须让请求失败，而不是静默丢文本。
struct FailingDecodeTokenizer(SimpleTokenizer);

impl TokenizerTrait for FailingDecodeTokenizer {
    fn try_encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        self.0.try_encode(text)
    }
    fn try_decode(&self, tokens: &[TokenId]) -> Result<String, String> {
        self.0.try_decode(tokens)
    }
    fn vocab_size(&self) -> u32 {
        self.0.vocab_size()
    }
    fn bos_token_id(&self) -> TokenId {
        self.0.bos_token_id()
    }
    fn eos_token_id(&self) -> TokenId {
        self.0.eos_token_id()
    }
    fn pad_token_id(&self) -> TokenId {
        self.0.pad_token_id()
    }
    fn create_decoder(&self) -> Box<dyn crate::tokenizer::IncrementalDecoder> {
        struct AlwaysFailDecoder;
        impl crate::tokenizer::IncrementalDecoder for AlwaysFailDecoder {
            fn push(&mut self, _token: TokenId) -> Result<Option<String>, String> {
                Err("simulated incremental decode failure".to_string())
            }
            fn finish(&mut self) -> Result<Option<String>, String> {
                Ok(None)
            }
        }
        Box::new(AlwaysFailDecoder)
    }
}

/// 单 token 解码返回固定字符串的测试 tokenizer：token 0 → "好"（3 字节）、
/// 1 → "A"、2 → "B"。用于验证 stop 序列的**字节偏移**处理。
struct FixedSegmentTokenizer;

impl TokenizerTrait for FixedSegmentTokenizer {
    fn try_encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        // 非空文本编码为单个 token（让请求有合法输入）。
        if text.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![0])
        }
    }
    fn try_decode(&self, tokens: &[TokenId]) -> Result<String, String> {
        let mut s = String::new();
        for &t in tokens {
            match t {
                0 => s.push('好'),
                1 => s.push('A'),
                2 => s.push('B'),
                _ => s.push('?'),
            }
        }
        Ok(s)
    }
    fn vocab_size(&self) -> u32 {
        4
    }
    fn bos_token_id(&self) -> TokenId {
        0
    }
    fn eos_token_id(&self) -> TokenId {
        3
    }
    fn pad_token_id(&self) -> TokenId {
        0
    }
    fn create_decoder(&self) -> Box<dyn IncrementalDecoder> {
        struct SegmentDecoder;
        impl IncrementalDecoder for SegmentDecoder {
            fn push(&mut self, token: TokenId) -> Result<Option<String>, String> {
                FixedSegmentTokenizer.try_decode(&[token]).map(Some)
            }
            fn finish(&mut self) -> Result<Option<String>, String> {
                Ok(None)
            }
        }
        Box::new(SegmentDecoder)
    }
}

#[test]
fn test_decoder_push_failure_fails_request_honestly() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(FailingDecodeTokenizer(SimpleTokenizer::new())),
        scheduler,
        Box::new(crate::test_utils::ConstantTokenExecutor { token: 65 }),
    )
    .unwrap();

    for limit in [2, 1] {
        engine
            .submit_request("decode failure", test_params(limit))
            .unwrap();
        let completed = engine.run();
        assert_eq!(completed.len(), 1);
        assert!(!completed[0].success, "max_tokens={limit}");
        assert!(completed[0]
            .error
            .as_deref()
            .unwrap()
            .contains("tokenizer decode failed"));
        assert_eq!(engine.num_live_decoders(), 0);
        assert_eq!(engine.memory_utilization(), 0.0);
    }
    assert_eq!(engine.get_metrics().failed_requests, 2);
}

#[test]
fn test_tokenizer_empty_prompt_does_not_poison_valid_batch() {
    let path = write_test_tokenizer_json();
    let mut engine = InferenceEngine::new(EngineConfig {
        tokenizer: TokenizerConfig {
            kind: TokenizerKind::HuggingFace,
            path: Some(path.clone()),
        },
        ..create_test_config()
    })
    .unwrap();
    fs::remove_file(path).unwrap();
    engine.submit_request("hello", test_params(1)).unwrap();
    assert!(matches!(
        engine.submit_request("  ", test_params(1)),
        Err(EngineError::EmptyInput)
    ));
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(completed[0].success);
}

#[test]
fn test_stop_inside_wordpiece_keeps_only_complete_chunks() {
    let path = write_test_tokenizer_json();
    let tokenizer = crate::tokenizer::HuggingFaceTokenizer::from_file(&path).unwrap();
    fs::remove_file(path).unwrap();
    let config = create_test_config();
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(tokenizer),
        Scheduler::new(config),
        Box::new(SequenceExecutor::new(vec![1, 2])),
    )
    .unwrap();
    engine
        .submit_request(
            "hello",
            GenerationParams {
                stop: vec!["orl".into()],
                ..test_params(2)
            },
        )
        .unwrap();
    // "hello" 的末尾 "o" 也是 "orl" 的前缀，需等下一片段再交付。
    assert!(engine.step_events().unwrap().chunks.is_empty());
    let last = engine.step_events().unwrap();
    assert_eq!(last.chunks.len(), 1);
    assert_eq!(last.chunks[0].1, "hello");
    assert_eq!(last.completed[0].output_text, "hello");
    assert_eq!(last.completed[0].output_tokens, vec![1]);
    assert_eq!(last.completed[0].finish_reason, Some(FinishReason::Stop));
}

/// HuggingFace 流式解码产生的中间片段与请求完成时的最终文本必须严格等价。
#[test]
fn test_streaming_equivalence_with_huggingface_decoder() {
    let path = write_test_tokenizer_json();
    let config = EngineConfig {
        max_model_len: 64,
        tokenizer: TokenizerConfig {
            kind: TokenizerKind::HuggingFace,
            path: Some(path.clone()),
        },
        ..create_test_config()
    };
    let mut engine = InferenceEngine::new(config).unwrap();

    let (request_id, _) = engine
        .submit_request(
            "hello world",
            GenerationParams {
                max_tokens: 4,
                ..GenerationParams::default()
            },
        )
        .unwrap();

    let mut streamed = String::new();
    let mut final_text = None;
    while engine.has_pending_work() {
        let events = engine.step_events().unwrap();
        for (rid, chunk, _logprobs) in &events.chunks {
            assert_eq!(*rid, request_id);
            streamed.push_str(chunk);
        }
        for completed in events.completed {
            final_text = Some(completed.output_text);
        }
    }

    assert_eq!(streamed, final_text.expect("request must complete"));
    assert_eq!(engine.num_live_decoders(), 0);

    let _ = fs::remove_file(path);
}

#[test]
fn test_gpu_timeout_exhausts_retries_then_fails_request() {
    // 执行器持续超时：重试 max_retry_attempts 次后必须放弃，
    // 将请求标记为失败并释放资源，而不是无限重试或静默挂起。
    let config = create_test_config(); // max_retry_attempts: 2
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(AlwaysTimeoutExecutor),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert!(
        completed[0].error.as_deref().unwrap_or("").contains("GPU"),
        "error should surface the GPU timeout, got {:?}",
        completed[0].error
    );
    assert!(!engine.has_pending_work());

    let metrics = engine.get_metrics();
    assert_eq!(metrics.failed_requests, 1);
    assert_eq!(metrics.completed_requests, 0);
}

#[test]
fn test_non_retry_safe_timeout_fails_without_replay() {
    // 非幂等后端（retry_safe=false）：GpuTimeout 后不得重放同一 batch，
    // execute 必须只被调用 1 次，请求直接失败。
    let config = create_test_config(); // max_retry_attempts: 2
    let scheduler = Scheduler::new(config.clone());
    let (executor, attempts) = NonRetrySafeTimeoutExecutor::new();
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(executor),
    )
    .unwrap();

    engine
        .submit_request("Hello", GenerationParams::default())
        .unwrap();
    let completed = engine.run();

    assert_eq!(completed.len(), 1);
    assert!(!completed[0].success);
    assert!(
        completed[0].error.as_deref().unwrap_or("").contains("GPU"),
        "error should surface the GPU timeout, got {:?}",
        completed[0].error
    );
    assert!(!engine.has_pending_work());
    assert_eq!(
        *attempts.lock().unwrap(),
        1,
        "non-retry-safe backend must not replay the batch on timeout"
    );
}

#[test]
fn test_completed_request_reports_finish_reason() {
    // PSERV-103：成功完成的请求必须区分停止原因——
    // 达到 max_tokens 截断 → Length，末 token 为 EOS → Stop。
    let config = create_test_config();
    // EOS 动态取自 tokenizer 而非硬编码，避免依赖默认 special token 配置。
    let eos = SimpleTokenizer::new().eos_token_id();
    // 恒生成一个确定 != EOS 的合法字符 id（65 是 'A'；若冲突则换 66）。
    let non_eos = if eos == 65 { 66 } else { 65 };

    // Length：执行器生成非 EOS token，请求被 max_tokens 截断。
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(ConstantTokenExecutor { token: non_eos }),
    )
    .unwrap();
    engine.submit_request("hi", test_params(3)).unwrap();
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].finish_reason, Some(FinishReason::Length));

    // Stop：执行器每一步都生成 EOS，请求在首个 token 后自然停止。
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(ConstantTokenExecutor { token: eos }),
    )
    .unwrap();
    engine.submit_request("hi", test_params(3)).unwrap();
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].finish_reason, Some(FinishReason::Stop));
}

#[test]
fn test_stop_sequence_truncates_output_and_reports_stop() {
    // PSERV-105：输出文本命中 stop 序列时请求立即停止；stop 序列本身
    // 从输出中移除（保留此前缀），finish_reason 为 Stop。
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        scheduler,
        // 逐 token 输出 A, A, B（SimpleTokenizer: 'A'=37, 'B'=38）：
        // 第 3 步文本 "AAB" 命中 "AB"@1
        Box::new(SequenceExecutor::new(vec![37, 37, 38])),
    )
    .unwrap();
    engine
        .submit_request(
            "hi",
            GenerationParams {
                max_tokens: 10,
                stop: vec!["AB".to_string()],
                logprobs: None,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    let result = &completed[0];
    assert!(result.success);
    // "AAB" 中 "AB" 起始于字符偏移 1 → 保留第 1 个 A，移除 AB
    assert_eq!(result.output_tokens, vec![37]);
    assert_eq!(result.output_text, "A");
    assert_eq!(result.finish_reason, Some(FinishReason::Stop));
    assert!(!engine.has_pending_work());
}

/// 统计 `try_decode` 调用次数的 tokenizer，用于验证 stop 扫描不再每步
/// 重新 decode 整个输出前缀。
struct CountingDecodeTokenizer {
    inner: SimpleTokenizer,
    decode_calls: Arc<AtomicUsize>,
}

impl TokenizerTrait for CountingDecodeTokenizer {
    fn try_encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        self.inner.try_encode(text)
    }
    fn try_decode(&self, tokens: &[TokenId]) -> Result<String, String> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.try_decode(tokens)
    }
    fn vocab_size(&self) -> u32 {
        self.inner.vocab_size()
    }
    fn bos_token_id(&self) -> TokenId {
        self.inner.bos_token_id()
    }
    fn eos_token_id(&self) -> TokenId {
        self.inner.eos_token_id()
    }
    fn pad_token_id(&self) -> TokenId {
        self.inner.pad_token_id()
    }
    fn create_decoder(&self) -> Box<dyn IncrementalDecoder> {
        self.inner.create_decoder()
    }
}

#[test]
fn test_stop_scan_decodes_incrementally_not_quadratically() {
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let decode_calls = Arc::new(AtomicUsize::new(0));
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(CountingDecodeTokenizer {
            inner: SimpleTokenizer::new(),
            decode_calls: decode_calls.clone(),
        }),
        scheduler,
        Box::new(ConstantTokenExecutor { token: 37 }), // 'A'
    )
    .unwrap();
    engine
        .submit_request(
            "hi",
            GenerationParams {
                max_tokens: 20,
                stop: vec!["ZZZ".to_string()],
                ..GenerationParams::default()
            },
        )
        .unwrap();

    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].output_tokens.len(), 20);

    // 旧实现每步 try_decode 整个前缀：约 20*21/2 = 210 次。
    // 增量实现只在请求结束时 decode 输入/输出各一次。
    let calls = decode_calls.load(Ordering::Relaxed);
    assert!(calls <= 4, "stop 扫描不应每步全量 decode，实际 {calls} 次");
}

#[test]
fn test_stop_sequence_hit_on_max_tokens_boundary_truncates() {
    // 回归：stop 命中与 max_tokens 到达发生在同一 step。update_sequences
    // 先把请求移入 completed_requests，旧实现只在 prefill/decode 中查找，
    // 于是 stop 文本泄漏、finish_reason 变成 Length。
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        scheduler,
        // 第 2 步输出 'B'，文本 "AB" 命中 stop，同时 max_tokens=2 到达。
        Box::new(SequenceExecutor::new(vec![37, 38])),
    )
    .unwrap();
    engine
        .submit_request(
            "hi",
            GenerationParams {
                max_tokens: 2,
                stop: vec!["AB".to_string()],
                logprobs: None,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    assert!(engine.step_events().unwrap().chunks.is_empty());
    let last = engine.step_events().unwrap();
    assert!(last.chunks.is_empty());
    assert_eq!(last.completed.len(), 1);
    let result = &last.completed[0];
    assert!(result.success);
    assert!(result.output_tokens.is_empty(), "stop 文本必须被截断");
    assert_eq!(result.output_text, "");
    assert_eq!(result.finish_reason, Some(FinishReason::Stop));
    assert!(!engine.has_pending_work());
}

#[test]
fn test_stop_prefix_is_flushed_only_on_success() {
    let config = create_test_config();
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        Scheduler::new(config),
        Box::new(ConstantTokenExecutor { token: 37 }),
    )
    .unwrap();
    for cancel in [true, false] {
        let (id, _) = engine
            .submit_request(
                "hi",
                GenerationParams {
                    stop: vec!["AAB".into()],
                    ..test_params(2)
                },
            )
            .unwrap();
        assert!(engine.step_events().unwrap().chunks.is_empty());
        if cancel {
            assert!(engine.cancel_request(id));
        }
        let last = engine.step_events().unwrap();
        let text: String = last.chunks.iter().map(|chunk| chunk.1.as_str()).collect();
        assert_eq!(text, if cancel { "" } else { "AA" });
        assert_eq!(last.completed[0].success, !cancel);
        assert!(engine.stream_buffers.is_empty());
        assert_eq!(engine.num_live_decoders(), 0);
    }
}

#[test]
fn test_stop_prefix_mismatch_flushes_chunks_and_logprobs_in_order() {
    let mut state = StreamBuffer::default();
    let mut req = Request::new(
        1,
        vec![3],
        GenerationParams {
            stop: vec!["好AB".into(), "AC".into()],
            ..Default::default()
        },
    );
    let mut chunks = Vec::new();
    for (token, text) in [(0, "好"), (1, "A"), (2, "D")] {
        req.output_tokens.push(token);
        let lp = TokenLogprobs {
            token,
            logprob: -0.5,
            top_logprobs: vec![],
        };
        assert_eq!(
            state.push(&req, (1, text.into(), Some(lp)), &mut chunks),
            None
        );
        if token != 2 {
            assert!(chunks.is_empty());
        }
    }
    assert_eq!(
        chunks.iter().map(|c| c.1.as_str()).collect::<String>(),
        "好AD"
    );
    assert_eq!(
        chunks
            .iter()
            .map(|c| c.2.as_ref().unwrap().token)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

#[test]
fn test_logprobs_follow_complete_characters_through_stop_and_eos() {
    for (stop, keep, expected) in [
        ("", None, 5),
        ("😀", Some(1), 1),
        ("a😀", Some(0), 0),
        ("😀Z", None, 5),
    ] {
        let mut state = StreamBuffer::default();
        let mut req = Request::new(
            1,
            vec![3],
            GenerationParams {
                stop: if stop.is_empty() {
                    vec![]
                } else {
                    vec![stop.into()]
                },
                logprobs: Some(1),
                ..Default::default()
            },
        );
        let mut chunks = Vec::new();
        let mut hit = None;
        // 1 和 2 合起来才解出表情，末尾 EOS 没有可见文本。
        for (token, text) in [(0, "a"), (1, ""), (2, "😀"), (3, "B"), (4, "")] {
            req.output_tokens.push(token);
            if token == 4 {
                req.state = RequestState::Completed;
            }
            let lp = TokenLogprobs {
                token,
                logprob: -0.5,
                top_logprobs: vec![],
            };
            let prior = chunks.len();
            hit = state.push(&req, (1, text.into(), Some(lp)), &mut chunks);
            if token == 1 {
                assert_eq!(chunks.len(), prior);
            }
            if hit.is_some() {
                break;
            }
        }
        assert_eq!(hit, keep);
        let tokens: Vec<_> = chunks.iter().map(|c| c.2.as_ref().unwrap().token).collect();
        assert_eq!(tokens, req.output_tokens[..expected], "stop={stop}");
    }
}

#[test]
fn test_stop_sequence_unicode_byte_offset_end_to_end() {
    // 输出 好AB，stop="AB"：按字节偏移截断后最终输出应为 "好"，
    // finish_reason="stop"（修复前会保留 stop 序列 "AB"）。
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config,
        Box::new(FixedSegmentTokenizer),
        scheduler,
        // 逐 token 输出 0(好), 1(A), 2(B)
        Box::new(SequenceExecutor::new(vec![0, 1, 2])),
    )
    .unwrap();
    engine
        .submit_request(
            "hi",
            GenerationParams {
                max_tokens: 10,
                stop: vec!["AB".to_string()],
                logprobs: None,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    let first = engine.step_events().unwrap();
    assert!(first.completed.is_empty());
    assert_eq!(first.chunks[0].1, "好");
    assert!(engine.step_events().unwrap().chunks.is_empty());
    let final_step = engine.step_events().unwrap();
    assert!(final_step.chunks.is_empty());
    assert_eq!(final_step.completed.len(), 1);
    let result = &final_step.completed[0];
    assert!(result.success);
    assert_eq!(result.output_text, "好");
    assert_eq!(result.output_tokens, vec![0]);
    assert_eq!(result.finish_reason, Some(FinishReason::Stop));
    assert!(engine.stream_buffers.is_empty());
}

#[test]
fn test_stop_sequence_unmatched_reports_length() {
    // PSERV-105：stop 序列未命中时，请求照常以 max_tokens 截断结束（Length）。
    let config = create_test_config();
    let scheduler = Scheduler::new(config.clone());
    let mut engine = InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::new()),
        scheduler,
        Box::new(ConstantTokenExecutor { token: 37 }), // 'A' A A ...
    )
    .unwrap();
    engine
        .submit_request(
            "hi",
            GenerationParams {
                max_tokens: 3,
                stop: vec!["Z".to_string()], // 永不出现
                logprobs: None,
                ..GenerationParams::default()
            },
        )
        .unwrap();
    let completed = engine.run();
    assert_eq!(completed.len(), 1);
    assert!(completed[0].success);
    assert_eq!(completed[0].output_text, "AAA");
    assert_eq!(completed[0].finish_reason, Some(FinishReason::Length));
}
