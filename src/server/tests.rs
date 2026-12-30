use super::admission::{
    admit_submission, cancel_flagged, delivery_events, engine_loop, request_event_channel,
    Admission, AppState, HttpRequestOutcome, InflightGuard, RequestEvent, RequestEvents,
    RequestGuard, ServerMetrics, SharedEngineMetrics, Submission, Waiter,
    SUBMISSION_QUEUE_CAPACITY,
};
use super::http_api::generation_params;
use super::openai_types::{
    logprobs_output, logprobs_output_at, ApiError, ChatCompletionRequest, ChatMessage,
    CompletionRequest,
};
use super::sse::{stream_response, stream_response_multi, StreamContext, StreamKind};
use super::templates::{build_chat_prompt, qwen2_chat_prompt};
use crate::config::{EngineConfig, TokenizerKind};
use crate::error::EngineError;
use crate::types::{
    CancellationReason, CompletedRequest, FinishReason, GenerationParams, RequestId,
};
use crate::InferenceEngine;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot, watch};

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
    }
}

#[test]
fn test_qwen2_chat_prompt_with_system() {
    let messages = vec![
        msg("system", "You are helpful"),
        msg("user", "Hello"),
        msg("assistant", "Hi there"),
    ];
    let prompt = qwen2_chat_prompt(&messages);
    assert_eq!(
        prompt,
        "<|im_start|>system\nYou are helpful<|im_end|>\n\
         <|im_start|>user\nHello<|im_end|>\n\
         <|im_start|>assistant\nHi there<|im_end|>\n\
         <|im_start|>assistant\n"
    );
}

#[test]
fn test_qwen2_chat_prompt_without_system() {
    let messages = vec![msg("user", "Hello"), msg("assistant", "Hi")];
    let prompt = qwen2_chat_prompt(&messages);
    assert_eq!(
        prompt,
        "<|im_start|>user\nHello<|im_end|>\n\
         <|im_start|>assistant\nHi<|im_end|>\n\
         <|im_start|>assistant\n"
    );
}

#[test]
fn test_build_chat_prompt_simple_keeps_role_concat() {
    let messages = vec![msg("user", "Hello"), msg("assistant", "Hi")];
    let prompt = build_chat_prompt(&TokenizerKind::Simple, &messages);
    assert_eq!(prompt, "user: Hello\nassistant: Hi");
}

#[test]
fn test_build_chat_prompt_huggingface_uses_qwen2() {
    let messages = vec![msg("user", "Hello")];
    let prompt = build_chat_prompt(&TokenizerKind::HuggingFace, &messages);
    assert_eq!(
        prompt,
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    );
}

/// B4 回归：HTTP 请求中的 `priority` 字段必须被解析并透传到
/// `GenerationParams`，而不是被静默丢弃。
#[test]
fn test_completion_request_parses_priority_field() {
    let body: CompletionRequest = serde_json::from_str(r#"{"prompt":"hi","priority":7}"#).unwrap();
    assert_eq!(body.priority, Some(7), "priority 字段应被解析");

    // 缺省时 priority 为 None（后续在 generation_params 中落为 0）
    let no_prio: CompletionRequest = serde_json::from_str(r#"{"prompt":"hi"}"#).unwrap();
    assert_eq!(no_prio.priority, None);
}

#[test]
fn test_chat_request_parses_priority_field() {
    let body: ChatCompletionRequest =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}],"priority":3}"#)
            .unwrap();
    assert_eq!(body.priority, Some(3));
}

#[test]
fn test_generation_params_passes_priority() {
    // greedy 参数必然合法，直接解构（ApiError 不派生 Debug/Display）
    let params = match generation_params(Some(8), Some(0.0), Some(1.0), Vec::new(), None, Some(7)) {
        Ok(p) => p,
        Err(_) => panic!("greedy 参数应通过校验"),
    };
    assert_eq!(params.priority, 7, "priority 应原样透传");

    // 缺省落为 0（调度器的默认优先级）
    let params = match generation_params(Some(8), Some(0.0), Some(1.0), Vec::new(), None, None) {
        Ok(p) => p,
        Err(_) => panic!("greedy 参数应通过校验"),
    };
    assert_eq!(params.priority, 0, "缺省 priority 应为 0");
}

// ===== PSRV-P0-001：取消所有权回归 =====
//
// 直接驱动 engine_loop / admit_submission / cancel_flagged：guard Drop
// 置位 watch → 引擎循环下一步检出 → 取消 + 终态排出 + 资源释放。
// 事件通道本身是同步屏障（Done 到达时 fail_sequence 已执行、槽位已
// 释放），无需 sleep。token 37 = 'A'（SimpleTokenizer 词表内，
// 每步产出非空文本片段）。

use crate::test_utils::{create_test_config, test_params, ConstantTokenExecutor};
use crate::{GPUExecutorTrait, Scheduler, SimpleTokenizer};
use std::time::Duration;
use tokio::time::timeout;

const TEST_TOKEN: crate::types::TokenId = 37; // 'A'
const EVENT_TIMEOUT: Duration = Duration::from_secs(10);

#[test]
fn logprob_offsets_include_wordpiece_spaces_and_delayed_characters() {
    let path = crate::test_utils::write_test_tokenizer_json();
    let tokenizer = crate::HuggingFaceTokenizer::from_file(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let lp = |token| crate::types::TokenLogprobs {
        token,
        logprob: -0.5,
        top_logprobs: vec![],
    };
    let out = logprobs_output(&[lp(1), lp(2), lp(1)], &tokenizer, 0);
    // hello world hello
    assert_eq!(out.text_offset, [0, 5, 11]);

    let mut events = delivery_events(vec![
        (1, String::new(), Some(lp(1))),
        (1, "😀".into(), Some(lp(2))),
        (1, "A".into(), Some(lp(1))),
    ]);
    let Some((1, RequestEvent::Chunk(text, logprobs))) = events.next() else {
        panic!("missing grouped event");
    };
    assert_eq!(text, "😀A");
    let out = logprobs_output_at(&logprobs, &tokenizer, 0, 3);
    assert_eq!(out.text_offset, [3, 3, 7]);
}

#[test]
fn delivery_groups_only_one_requests_consecutive_logprobs() {
    let lp = |token| {
        Some(crate::types::TokenLogprobs {
            token,
            logprob: -0.5,
            top_logprobs: Vec::new(),
        })
    };
    let mut events = delivery_events(vec![
        (1, "A".into(), lp(37)),
        (1, "B".into(), lp(38)),
        (2, "C".into(), None),
    ]);
    let Some((1, RequestEvent::Chunk(text, logprobs))) = events.next() else {
        panic!("missing first event");
    };
    assert_eq!(text, "AB");
    let out = logprobs_output_at(&logprobs, &SimpleTokenizer::new(), 0, 3);
    assert_eq!(out.tokens, ["A", "B"]);
    assert_eq!(out.text_offset, [3, 4]);
    assert!(
        matches!(events.next(), Some((2, RequestEvent::Chunk(text, lp))) if text == "C" && lp.is_empty())
    );
    assert!(events.next().is_none());
}

#[derive(Default)]
struct ProbeState {
    steps: AtomicU64,
    finished: std::sync::Mutex<Vec<crate::types::SeqId>>,
}

struct ProbeExecutor {
    token: crate::types::TokenId,
    fail_at: Option<u64>,
    probe: Arc<ProbeState>,
}

impl GPUExecutorTrait for ProbeExecutor {
    fn execute(
        &mut self,
        batch: &crate::types::ExecutionBatch,
    ) -> Result<crate::types::ExecutionOutput, EngineError> {
        let step = self.probe.steps.fetch_add(1, Ordering::Relaxed) + 1;
        if self.fail_at == Some(step) {
            return Err(EngineError::KernelLaunchFailed("probe failure".into()));
        }
        Ok(crate::types::ExecutionOutput {
            next_tokens: vec![self.token; batch.seq_ids.len()],
            seq_ids: batch.seq_ids.clone(),
            logprobs: Vec::new(),
        })
    }

    fn sequences_finished(&mut self, seq_ids: &[crate::types::SeqId]) {
        self.probe
            .finished
            .lock()
            .unwrap()
            .extend_from_slice(seq_ids);
    }
}

fn spawn_probe(
    config: EngineConfig,
    token: crate::types::TokenId,
    fail_at: Option<u64>,
) -> (LoopHarness, Arc<ProbeState>) {
    let probe = Arc::new(ProbeState::default());
    let engine = loop_engine(
        &config,
        Box::new(ProbeExecutor {
            token,
            fail_at,
            probe: probe.clone(),
        }),
    );
    (spawn_loop(engine, config), probe)
}

fn loop_engine(config: &EngineConfig, executor: Box<dyn GPUExecutorTrait>) -> InferenceEngine {
    InferenceEngine::with_components(
        config.clone(),
        Box::new(SimpleTokenizer::without_special_tokens()),
        Scheduler::new(config.clone()),
        executor,
    )
    .expect("test engine must build")
}

/// 绕过 HTTP 层直接驱动引擎循环的测试夹具：
/// 真实的 Submission/RequestGuard/Waiter 路径，submit 走 AppState::submit。
struct LoopHarness {
    state: Arc<AppState>,
    shutdown_tx: watch::Sender<bool>,
    engine_metrics: Arc<SharedEngineMetrics>,
    join: tokio::task::JoinHandle<()>,
}

impl Drop for LoopHarness {
    fn drop(&mut self) {
        self.join.abort();
    }
}

fn spawn_loop(engine: InferenceEngine, config: EngineConfig) -> LoopHarness {
    let tokenizer = engine.tokenizer();
    let (submit_tx, submit_rx) = mpsc::channel(SUBMISSION_QUEUE_CAPACITY);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let readyz_shutdown_rx = shutdown_rx.clone();
    let engine_metrics = Arc::new(SharedEngineMetrics::default());
    let join = tokio::spawn(engine_loop(
        engine,
        submit_rx,
        engine_metrics.clone(),
        shutdown_rx,
        // 与 create_router_with_engine_and_shutdown 相同：循环自持保活
        // sender，通道只在显式 send(true) 时置位。
        shutdown_tx.clone(),
    ));
    let state = Arc::new(AppState {
        config,
        submit_tx,
        shutdown_rx: readyz_shutdown_rx,
        metrics: Arc::new(ServerMetrics::default()),
        engine_metrics: engine_metrics.clone(),
        response_counter: Arc::new(AtomicU64::new(1)),
        tokenizer,
    });
    LoopHarness {
        state,
        shutdown_tx,
        engine_metrics,
        join,
    }
}

async fn submit_ok(
    state: &Arc<AppState>,
    prompt: &str,
    params: GenerationParams,
) -> (Admission, RequestEvents, RequestGuard) {
    match state
        .submit(
            prompt,
            params,
            true,
            HttpRequestOutcome::new(&state.metrics),
        )
        .await
    {
        Ok(v) => v,
        Err(_) => panic!("submit must succeed"),
    }
}

async fn next_event(events: &mut RequestEvents) -> Option<RequestEvent> {
    timeout(EVENT_TIMEOUT, events.recv())
        .await
        .expect("timed out waiting for request event")
}

/// 屏障：等到该请求的第一个 Chunk（说明已进入 decode）。
async fn await_chunk(events: &mut RequestEvents) {
    match next_event(events).await {
        Some(RequestEvent::Chunk(..)) => {}
        Some(RequestEvent::Done(done)) => {
            panic!("expected chunk, got terminal (success={})", done.success)
        }
        None => panic!("event channel closed before any chunk"),
    }
}

/// 屏障：等到终态 Done。
async fn await_done(events: &mut RequestEvents) -> CompletedRequest {
    loop {
        match next_event(events).await {
            Some(RequestEvent::Done(done)) => return done,
            Some(RequestEvent::Chunk(..)) => continue,
            None => panic!("event channel closed without Done"),
        }
    }
}

fn assert_cancelled(done: &CompletedRequest) {
    assert!(!done.success, "cancelled request must not be success");
    assert!(done.cancellation.is_some(), "cancellation must be typed");
    let msg = done.error.as_deref().unwrap_or("");
    assert!(
        msg.contains("cancelled"),
        "expected cancellation reason, got: {msg}"
    );
}

/// 有界轮询指标快照：引擎循环每步结束刷新 SharedEngineMetrics。
async fn await_metric(counter: &AtomicU64, target: u64, what: &str) {
    for _ in 0..10_000 {
        if counter.load(Ordering::Relaxed) == target {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("timed out waiting for {what} == {target}");
}

/// guard Drop → decode 中请求被主动取消：终态恰好一次、原因含
/// cancelled、序列槽位释放（Done 到达即已释放）。
#[tokio::test]
async fn cancel_decode_request_via_guard_drop() {
    let config = create_test_config();
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    let (admission, mut events, guard) =
        submit_ok(&harness.state, "hello", test_params(1000)).await;
    await_chunk(&mut events).await; // 已进入 decode

    drop(guard);
    let done = await_done(&mut events).await;
    assert_eq!(done.request_id, admission.request_id);
    assert_cancelled(&done);
    // 恰好一次终态：Done 之后 waiter 移除、发送端 drop，通道关闭。
    assert!(next_event(&mut events).await.is_none());
    await_metric(
        &harness.engine_metrics.active_sequences,
        0,
        "active_sequences",
    )
    .await;
    drop(harness);
}

/// guard Drop → pending 中请求被取消：不产生任何 token、终态正常排出。
#[tokio::test]
async fn cancel_pending_request_via_guard_drop() {
    // batch=1 + 长 decode 占用者：第二个请求永远停在 pending。
    let mut config = create_test_config();
    config.max_batch_size = 1;
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    let (_adm_a, mut events_a, guard_a) = submit_ok(&harness.state, "hog", test_params(1000)).await;
    await_chunk(&mut events_a).await; // A 已进入 decode，占住每步唯一 batch 槽

    let (_adm_b, mut events_b, guard_b) =
        submit_ok(&harness.state, "pending", test_params(8)).await;
    drop(guard_b);
    let done_b = await_done(&mut events_b).await;
    assert_cancelled(&done_b);
    assert!(
        done_b.output_tokens.is_empty(),
        "pending-stage cancel must not produce tokens"
    );

    // A 不受影响，仍在产出片段（无串扰）。
    await_chunk(&mut events_a).await;
    drop(guard_a);
    assert_cancelled(&await_done(&mut events_a).await);
    drop(harness);
}

/// 排队期 owner 消失 → 准入预检跳过：不分配调度/KV 资源。
/// 同时覆盖 `has_changed()` 的 Err 分支（sender 全 drop）。
#[tokio::test]
async fn admission_precheck_skips_cancelled_submission() {
    let config = create_test_config();
    let mut engine = loop_engine(
        &config,
        Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
    );
    let mut waiters: HashMap<RequestId, Waiter> = HashMap::new();
    let (admit_tx, mut admit_rx) = oneshot::channel();
    let (events_tx, _events_rx) = request_event_channel(64);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    // 等价于 guard Drop：sender 消失即 owner 消失。
    drop(cancel_tx);

    admit_submission(
        &mut engine,
        Submission {
            prompt: "x".to_string(),
            params: test_params(4),
            admit: admit_tx,
            events: events_tx,
            cancel: cancel_rx,
            outcome: HttpRequestOutcome::new(&Arc::new(ServerMetrics::default())),
        },
        &mut waiters,
    );

    assert!(
        waiters.is_empty(),
        "cancelled submission must not get a waiter"
    );
    assert!(
        !engine.has_pending_work(),
        "cancelled submission must not allocate a sequence"
    );
    // admit 回执被丢弃：sender 已 drop，对端收 Closed。
    assert!(matches!(
        admit_rx.try_recv(),
        Err(oneshot::error::TryRecvError::Closed)
    ));
}

/// cancel_flagged 单元级：pending 态请求被取消、终态排出、waiter 移除。
#[tokio::test]
async fn cancel_flagged_dispatches_terminal_for_pending() {
    let config = create_test_config();
    let mut engine = loop_engine(
        &config,
        Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
    );
    let (request_id, _prompt_tokens) = engine
        .submit_request("hello", test_params(8))
        .expect("admission must succeed"); // Pending：从未 step
    let (events_tx, mut events_rx) = request_event_channel(64);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let guard = RequestGuard { cancel: cancel_tx };
    let mut waiters = HashMap::new();
    waiters.insert(
        request_id,
        Waiter {
            events: events_tx,
            cancel: cancel_rx,
            delivery_error: None,
            outcome: HttpRequestOutcome::new(&Arc::new(ServerMetrics::default())),
        },
    );
    let (_shutdown_keepalive, shutdown_rx) = watch::channel(false);

    drop(guard);
    cancel_flagged(&mut engine, &mut waiters, &shutdown_rx);

    assert!(waiters.is_empty(), "terminal dispatch must remove waiter");
    let done = await_done(&mut events_rx).await;
    assert_eq!(done.request_id, request_id);
    assert_cancelled(&done);
    assert_eq!(engine.get_metrics().active_sequences, 0);
    assert!(!engine.has_pending_work());
}

/// shutdown 广播：全部在途请求被取消，终态逐一排出。
#[tokio::test]
async fn shutdown_broadcast_cancels_all_inflight() {
    let config = create_test_config();
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    let (_adm_a, mut events_a, _guard_a) = submit_ok(&harness.state, "a", test_params(1000)).await;
    let (_adm_b, mut events_b, _guard_b) = submit_ok(&harness.state, "b", test_params(1000)).await;
    await_chunk(&mut events_a).await;
    await_chunk(&mut events_b).await;

    harness.shutdown_tx.send(true).expect("loop alive");

    assert_cancelled(&await_done(&mut events_a).await);
    assert_cancelled(&await_done(&mut events_b).await);
    await_metric(
        &harness.engine_metrics.active_sequences,
        0,
        "active_sequences",
    )
    .await;
    drop(harness);
}

/// 无跨请求串扰：取消 A 不影响 B 正常完成。
#[tokio::test]
async fn cancelling_one_request_does_not_affect_others() {
    let config = create_test_config();
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    let (_adm_a, mut events_a, guard_a) =
        submit_ok(&harness.state, "long", test_params(1000)).await;
    let (_adm_b, mut events_b, _guard_b) = submit_ok(&harness.state, "short", test_params(2)).await;
    await_chunk(&mut events_a).await;
    await_chunk(&mut events_b).await;

    drop(guard_a);
    assert_cancelled(&await_done(&mut events_a).await);

    let done_b = await_done(&mut events_b).await;
    assert!(done_b.success, "sibling request must complete normally");
    drop(harness);
}

/// n>1 部分准入失败：已准入候选被显式取消且槽位立即释放。
/// Done 到达时 fail_sequence 已执行——新请求立即准入成功即证明。
#[tokio::test]
async fn partial_admission_failure_releases_admitted_candidate() {
    let mut config = create_test_config();
    config.max_num_seqs = 1;
    config.max_batch_size = 1; // 同步收紧：满足 validate 关系校验
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    // 候选 1 准入并占住唯一序列槽。
    let (_adm1, mut events1, guard1) = submit_ok(&harness.state, "first", test_params(1000)).await;
    await_chunk(&mut events1).await;

    // 候选 2 准入必然失败（并发上限）。
    match harness
        .state
        .submit(
            "second",
            test_params(8),
            true,
            HttpRequestOutcome::new(&harness.state.metrics),
        )
        .await
    {
        Err(ApiError::Overloaded(_)) => {}
        _ => panic!("candidate 2 must fail admission with Overloaded"),
    }

    // respond_generation 的对应动作：drop 已收集 guard → 主动取消。
    drop(guard1);
    assert_cancelled(&await_done(&mut events1).await);

    // Done 到达 = 槽位已释放：新请求必须立即准入并正常完成。
    let (_adm3, mut events3, _guard3) = submit_ok(&harness.state, "third", test_params(2)).await;
    assert!(await_done(&mut events3).await.success);
    drop(harness);
}

/// 终态后 drop guard 是无害 no-op：waiter 已移除、id 不复用，
/// 后续请求不受影响。
#[tokio::test]
async fn guard_drop_after_completion_is_harmless() {
    let config = create_test_config();
    let harness = spawn_loop(
        loop_engine(
            &config,
            Box::new(ConstantTokenExecutor { token: TEST_TOKEN }),
        ),
        config,
    );
    let (_adm, mut events, guard) = submit_ok(&harness.state, "done", test_params(1)).await;
    assert!(await_done(&mut events).await.success);

    drop(guard); // 终态后 drop：不得产生幻影失败
    let (_adm2, mut events2, _guard2) = submit_ok(&harness.state, "next", test_params(1)).await;
    assert!(await_done(&mut events2).await.success);
    await_metric(
        &harness.engine_metrics.failed_requests,
        0,
        "failed_requests",
    )
    .await;
    drop(harness);
}

#[tokio::test]
async fn overflow_has_priority_terminal_and_releases_once() {
    let config = EngineConfig {
        event_channel_capacity: 1,
        ..create_test_config()
    };
    let (harness, probe) = spawn_probe(config, TEST_TOKEN, None);
    let (_admission, mut events, guard) =
        submit_ok(&harness.state, "slow", test_params(1000)).await;
    await_metric(
        &harness.engine_metrics.failed_requests,
        1,
        "overflow failure",
    )
    .await;
    assert_eq!(events.chunks.len(), 1);
    match next_event(&mut events).await {
        Some(RequestEvent::Done(done)) => {
            assert!(!done.success);
            assert_eq!(
                done.error.as_deref(),
                Some("slow consumer: event channel overflow")
            );
        }
        _ => panic!("full mailbox must not hide failure behind text"),
    }
    assert!(next_event(&mut events).await.is_none());
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
    assert_eq!(
        harness
            .engine_metrics
            .active_sequences
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        harness
            .engine_metrics
            .kv_utilization_bp
            .load(Ordering::Relaxed),
        0
    );
    drop(guard);
    // unary 不订阅文本，即使容量 1、输出远大于容量也必须成功。
    let generated = match harness
        .state
        .generate(
            "healthy",
            test_params(100),
            HttpRequestOutcome::new(&harness.state.metrics),
        )
        .await
    {
        Ok(generated) => generated,
        Err(_) => panic!("slow client must not stall a subsequent unary request"),
    };
    assert_eq!(generated.completion_tokens, 100);
    assert_eq!(probe.finished.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn last_step_overflow_is_not_http_success() {
    let config = EngineConfig {
        event_channel_capacity: 1,
        ..create_test_config()
    };
    let (harness, probe) = spawn_probe(config, TEST_TOKEN, None);
    let (_admission, mut events, _guard) = submit_ok(&harness.state, "last", test_params(2)).await;
    await_metric(
        &harness.engine_metrics.completed_requests,
        1,
        "engine completion",
    )
    .await;
    let done = await_done(&mut events).await;
    assert!(
        !done.success,
        "computed output is not necessarily delivered output"
    );
    assert_eq!(
        done.error.as_deref(),
        Some("slow consumer: event channel overflow")
    );
    assert!(done.finish_reason.is_none());
    assert!(
        done.cancellation.is_none(),
        "overflow is failure, not cancellation"
    );
    assert_eq!(
        harness.state.metrics.errors_total.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        harness
            .engine_metrics
            .failed_requests
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        harness
            .engine_metrics
            .cancelled_requests
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(done.output_tokens.len(), 2);
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
    assert!(next_event(&mut events).await.is_none());
}

#[tokio::test]
async fn success_drains_all_text_before_terminal() {
    let config = EngineConfig {
        event_channel_capacity: 3,
        ..create_test_config()
    };
    let (harness, probe) = spawn_probe(config, TEST_TOKEN, None);
    let (_admission, mut events, _guard) = submit_ok(&harness.state, "drain", test_params(3)).await;
    await_metric(
        &harness.engine_metrics.completed_requests,
        1,
        "engine completion",
    )
    .await;
    let mut text = String::new();
    for _ in 0..3 {
        match next_event(&mut events).await {
            Some(RequestEvent::Chunk(chunk, _)) => text.push_str(&chunk),
            _ => panic!("success terminal must not overtake buffered text"),
        }
    }
    assert_eq!(text, "AAA");
    assert!(await_done(&mut events).await.success);
    assert!(next_event(&mut events).await.is_none());
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn closed_text_channel_waits_for_terminal() {
    for (success, cancellation) in [
        (true, None),
        (false, None),
        (false, Some(CancellationReason::ServerShutdown)),
    ] {
        let (sender, mut events) = request_event_channel(1);
        drop(sender.chunks);
        let mut receiving = Box::pin(events.recv());
        assert!(
            futures_util::poll!(&mut receiving).is_pending(),
            "text EOF must not replace an outstanding terminal"
        );
        let expected = CompletedRequest {
            request_id: 1,
            input_text: None,
            output_text: String::new(),
            output_tokens: Vec::new(),
            success,
            error: (!success).then(|| "terminal failure".into()),
            cancellation,
            finish_reason: success.then_some(FinishReason::Length),
            logprobs: None,
        };
        sender.done.send(expected.clone()).unwrap();
        match timeout(EVENT_TIMEOUT, receiving).await.unwrap() {
            Some(RequestEvent::Done(actual)) => {
                assert_eq!(actual.success, expected.success);
                assert_eq!(actual.error, expected.error);
                assert_eq!(actual.cancellation, expected.cancellation);
                assert_eq!(actual.finish_reason, expected.finish_reason);
            }
            _ => panic!("the real terminal must be delivered"),
        }
        assert!(next_event(&mut events).await.is_none());
    }
}

#[tokio::test]
async fn closed_text_and_terminal_channels_end_events() {
    let (sender, mut events) = request_event_channel(1);
    drop(sender);
    assert!(next_event(&mut events).await.is_none());
    assert!(next_event(&mut events).await.is_none());
}

#[tokio::test]
async fn slow_consumer_does_not_block_concurrent_unary() {
    let config = EngineConfig {
        event_channel_capacity: 1,
        ..create_test_config()
    };
    let (harness, probe) = spawn_probe(config, TEST_TOKEN, None);
    let (_admission, mut slow_events, _guard) =
        submit_ok(&harness.state, "slow", test_params(1000)).await;
    match harness
        .state
        .generate(
            "healthy",
            test_params(100),
            HttpRequestOutcome::new(&harness.state.metrics),
        )
        .await
    {
        Ok(generated) => assert_eq!(generated.completion_tokens, 100),
        Err(_) => panic!("bounded stream must not block another request"),
    }
    let done = await_done(&mut slow_events).await;
    assert_eq!(
        done.error.as_deref(),
        Some("slow consumer: event channel overflow")
    );
    assert_eq!(probe.finished.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn cancel_during_silent_decode_does_not_require_chunk() {
    let (harness, probe) = spawn_probe(create_test_config(), 0, None);
    let (_admission, mut events, guard) =
        submit_ok(&harness.state, "silent", test_params(1000)).await;
    await_metric(&harness.engine_metrics.active_sequences, 1, "silent decode").await;
    assert!(events.chunks.is_empty(), "PAD produces no text");
    drop(guard);
    assert_cancelled(&await_done(&mut events).await);
    let steps_after_terminal = probe.steps.load(Ordering::Relaxed);
    tokio::task::yield_now().await;
    assert_eq!(probe.steps.load(Ordering::Relaxed), steps_after_terminal);
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
    assert_eq!(
        harness
            .engine_metrics
            .kv_utilization_bp
            .load(Ordering::Relaxed),
        0
    );
}

#[tokio::test]
async fn backend_failure_preempts_buffered_text_and_releases_once() {
    let (harness, probe) = spawn_probe(create_test_config(), TEST_TOKEN, Some(2));
    let (_admission, mut events, _guard) =
        submit_ok(&harness.state, "fail", test_params(100)).await;
    await_metric(
        &harness.engine_metrics.failed_requests,
        1,
        "backend failure",
    )
    .await;
    assert_eq!(events.chunks.len(), 1);
    match next_event(&mut events).await {
        Some(RequestEvent::Done(done)) => {
            assert!(!done.success);
            assert!(done.error.unwrap().contains("probe failure"));
        }
        _ => panic!("backend failure must preempt queued text"),
    }
    assert!(next_event(&mut events).await.is_none());
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
    assert_eq!(
        harness
            .engine_metrics
            .kv_utilization_bp
            .load(Ordering::Relaxed),
        0
    );
}

#[tokio::test]
async fn shutdown_wakes_idle_loop_and_false_is_not_shutdown() {
    let (harness, probe) = spawn_probe(create_test_config(), TEST_TOKEN, None);
    harness.shutdown_tx.send(false).unwrap();
    let (_admission, mut events, _guard) =
        submit_ok(&harness.state, "still alive", test_params(1)).await;
    assert!(await_done(&mut events).await.success);
    harness.shutdown_tx.send(true).unwrap();
    timeout(EVENT_TIMEOUT, harness.state.submit_tx.closed())
        .await
        .unwrap();
    assert!(harness
        .state
        .submit(
            "after shutdown",
            test_params(1),
            true,
            HttpRequestOutcome::new(&harness.state.metrics)
        )
        .await
        .is_err());
    assert_eq!(probe.finished.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn shutdown_rejects_queued_submissions_without_execution() {
    let (harness, probe) = spawn_probe(create_test_config(), TEST_TOKEN, None);
    let mut admissions = Vec::new();
    let mut guards = Vec::new();
    // current-thread runtime：入队与置位之间没有 await，worker 尚未被调度。
    for _ in 0..3 {
        let (admit, result) = oneshot::channel();
        let (events, _receiver) = request_event_channel(1);
        let (cancel, cancel_rx) = watch::channel(false);
        guards.push(RequestGuard { cancel });
        admissions.push(result);
        assert!(harness
            .state
            .submit_tx
            .try_send(Submission {
                prompt: "queued".into(),
                params: test_params(1),
                admit,
                events,
                cancel: cancel_rx,
                outcome: HttpRequestOutcome::new(&harness.state.metrics),
            })
            .is_ok());
    }
    harness.shutdown_tx.send(true).unwrap();
    for result in admissions {
        assert!(matches!(
            timeout(EVENT_TIMEOUT, result).await.unwrap().unwrap(),
            Err(EngineError::ShuttingDown)
        ));
    }
    assert_eq!(probe.steps.load(Ordering::Relaxed), 0);
    assert!(probe.finished.lock().unwrap().is_empty());
}

#[tokio::test]
async fn multi_failure_cancels_sibling_before_done_is_read() {
    use http_body_util::BodyExt;

    let (harness, _probe) = spawn_probe(create_test_config(), TEST_TOKEN, None);
    let (failed_tx, failed_events) = request_event_channel(1);
    let (_sibling_tx, sibling_events) = request_event_channel(1);
    let (cancel_a, _cancel_a_rx) = watch::channel(false);
    let (cancel_b, cancel_b_rx) = watch::channel(false);
    drop(failed_tx.chunks);
    assert!(failed_tx
        .done
        .send(CompletedRequest {
            request_id: 1,
            input_text: None,
            output_text: String::new(),
            output_tokens: Vec::new(),
            success: false,
            error: Some("candidate failure".into()),
            cancellation: None,
            finish_reason: None,
            logprobs: None,
        })
        .is_ok());
    let response = stream_response_multi(
        StreamContext {
            state: &harness.state,
            kind: StreamKind::Completion,
            id_prefix: "cmpl",
            model: "test-model",
            prompt_tokens: 1,
            k: 1,
            inflight: InflightGuard::new(&harness.state.metrics),
        },
        vec![failed_events, sibling_events],
        vec![
            RequestGuard { cancel: cancel_a },
            RequestGuard { cancel: cancel_b },
        ],
    );
    let mut body = response.into_body();
    let first = timeout(EVENT_TIMEOUT, body.frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let text = std::str::from_utf8(first.data_ref().unwrap()).unwrap();
    assert!(text.contains("candidate failure"));
    assert_eq!(
        harness.state.metrics.errors_total.load(Ordering::Relaxed),
        1
    );
    assert!(!text.contains("[DONE]"));
    assert!(
        *cancel_b_rx.borrow(),
        "sibling cancellation cannot wait for further body polling"
    );
    drop(body);
    assert_eq!(
        harness
            .state
            .metrics
            .inflight_requests
            .load(Ordering::Relaxed),
        0
    );
}

#[tokio::test]
async fn premature_sse_closure_counts_one_http_error_for_single_and_multi() {
    use axum::body::to_bytes;

    for n in [1, 3] {
        let (harness, _) = spawn_probe(create_test_config(), TEST_TOKEN, None);
        let mut streams = Vec::new();
        let mut guards = Vec::new();
        for _ in 0..n {
            let (sender, events) = request_event_channel(1);
            drop(sender); // 引擎消失，没有 Done。
            streams.push(events);
            let (cancel, _) = watch::channel(false);
            guards.push(RequestGuard { cancel });
        }
        let ctx = StreamContext {
            state: &harness.state,
            kind: StreamKind::Completion,
            id_prefix: "cmpl",
            model: "test-model",
            prompt_tokens: 1,
            k: 1,
            inflight: InflightGuard::new(&harness.state.metrics),
        };
        let response = if n == 1 {
            stream_response(ctx, streams.pop().unwrap(), guards.pop().unwrap())
        } else {
            stream_response_multi(ctx, streams, guards)
        };
        let body = timeout(EVENT_TIMEOUT, to_bytes(response.into_body(), usize::MAX))
            .await
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&body).unwrap();
        assert!(text.contains("engine loop ended before"));
        assert_eq!(text.matches("\"error\"").count(), 1);
        assert_eq!(text.matches("data: [DONE]").count(), 1);
        assert!(!text.contains("\"usage\""));
        assert_eq!(
            harness.state.metrics.errors_total.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            harness
                .state
                .metrics
                .inflight_requests
                .load(Ordering::Relaxed),
            0
        );
    }
}
