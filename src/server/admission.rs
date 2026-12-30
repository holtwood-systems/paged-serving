use super::openai_types::{generation_result, ApiError, GenerationResult};
use crate::config::EngineConfig;
use crate::engine::{EngineMetrics, StepChunk};
use crate::error::EngineError;
use crate::tokenizer::TokenizerTrait;
use crate::types::{
    CancellationReason, CompletedRequest, GenerationParams, RequestId, TokenLogprobs,
};
use crate::InferenceEngine;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, watch};

pub(super) const SUBMISSION_QUEUE_CAPACITY: usize = 1024;

#[derive(Default)]
pub(super) struct ServerMetrics {
    pub(super) requests_total: AtomicU64,
    pub(super) errors_total: AtomicU64,
    pub(super) inflight_requests: AtomicU64,
    pub(super) streaming_requests_total: AtomicU64,
}

impl ServerMetrics {
    pub(super) fn render(&self) -> String {
        format!(
            "# HELP paged_requests_total Completion and chat HTTP requests, including rejected requests.\n\
             # TYPE paged_requests_total counter\npaged_requests_total {}\n\
             # HELP paged_errors_total HTTP requests with rejection or generation/delivery failure, counted once; excludes cancellation.\n\
             # TYPE paged_errors_total counter\npaged_errors_total {}\n\
             # HELP paged_inflight_requests HTTP requests with an active handler or SSE body.\n\
             # TYPE paged_inflight_requests gauge\npaged_inflight_requests {}\n\
             # HELP paged_streaming_requests_total HTTP requests admitted to SSE, regardless of candidate count.\n\
             # TYPE paged_streaming_requests_total counter\npaged_streaming_requests_total {}\n",
            self.requests_total.load(Ordering::Relaxed),
            self.errors_total.load(Ordering::Relaxed),
            self.inflight_requests.load(Ordering::Relaxed),
            self.streaming_requests_total.load(Ordering::Relaxed),
        )
    }
}

/// 引擎指标共享快照：由引擎循环每步结束后写入，/metrics 读取。
/// `kv_utilization_bp` 用 basis points（万分之）存储，避免 f32 原子。
#[derive(Default)]
pub(super) struct SharedEngineMetrics {
    pub(super) active_sequences: AtomicU64,
    pub(super) kv_utilization_bp: AtomicU64,
    pub(super) completed_requests: AtomicU64,
    pub(super) failed_requests: AtomicU64,
    pub(super) cancelled_requests: AtomicU64,
    pub(super) total_tokens_generated: AtomicU64,
    pub(super) step_count: AtomicU64,
    pub(super) step_duration_us_total: AtomicU64,
    pub(super) last_step_duration_us: AtomicU64,
}

impl SharedEngineMetrics {
    pub(super) fn record_step_duration(&self, elapsed: Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        self.step_count.fetch_add(1, Ordering::Relaxed);
        self.step_duration_us_total.fetch_add(us, Ordering::Relaxed);
        self.last_step_duration_us.store(us, Ordering::Relaxed);
    }

    pub(super) fn update(&self, metrics: &EngineMetrics) {
        self.active_sequences
            .store(metrics.active_sequences as u64, Ordering::Relaxed);
        self.kv_utilization_bp.store(
            (metrics.memory_utilization.clamp(0.0, 1.0) * 10_000.0).round() as u64,
            Ordering::Relaxed,
        );
        self.completed_requests
            .store(metrics.completed_requests, Ordering::Relaxed);
        self.failed_requests
            .store(metrics.failed_requests, Ordering::Relaxed);
        self.cancelled_requests
            .store(metrics.cancelled_requests, Ordering::Relaxed);
        self.total_tokens_generated
            .store(metrics.total_tokens_generated, Ordering::Relaxed);
    }

    pub(super) fn render(&self) -> String {
        format!(
            "# HELP paged_engine_active_sequences Candidates in prefill or decode, excluding pending candidates.\n\
             # TYPE paged_engine_active_sequences gauge\npaged_engine_active_sequences {}\n\
             # HELP paged_engine_kv_utilization Logical KV block utilization as a fraction from 0 to 1.\n\
             # TYPE paged_engine_kv_utilization gauge\npaged_engine_kv_utilization {}\n\
             # HELP paged_engine_completed_requests Successfully computed candidates, not HTTP delivery acknowledgements.\n\
             # TYPE paged_engine_completed_requests counter\npaged_engine_completed_requests {}\n\
             # HELP paged_engine_failed_requests Failed candidates, excluding cancellation.\n\
             # TYPE paged_engine_failed_requests counter\npaged_engine_failed_requests {}\n\
             # HELP paged_engine_cancelled_requests Candidates cancelled before completion, including client exit and shutdown.\n\
             # TYPE paged_engine_cancelled_requests counter\npaged_engine_cancelled_requests {}\n\
             # HELP paged_engine_tokens_generated_total Generated tokens from all terminal candidates, including failed or cancelled candidates.\n\
             # TYPE paged_engine_tokens_generated_total counter\npaged_engine_tokens_generated_total {}\n\
             # HELP paged_engine_step_duration_seconds_sum Cumulative wall-clock duration of non-idle engine steps in seconds.\n\
             # TYPE paged_engine_step_duration_seconds_sum counter\npaged_engine_step_duration_seconds_sum {:.6}\n\
             # HELP paged_engine_step_duration_seconds_count Total number of non-idle engine steps executed.\n\
             # TYPE paged_engine_step_duration_seconds_count counter\npaged_engine_step_duration_seconds_count {}\n\
             # HELP paged_engine_last_step_duration_seconds Wall-clock duration of the most recent non-idle engine step in seconds.\n\
             # TYPE paged_engine_last_step_duration_seconds gauge\npaged_engine_last_step_duration_seconds {:.6}\n",
            self.active_sequences.load(Ordering::Relaxed),
            (self.kv_utilization_bp.load(Ordering::Relaxed) as f64) / 10_000.0,
            self.completed_requests.load(Ordering::Relaxed),
            self.failed_requests.load(Ordering::Relaxed),
            self.cancelled_requests.load(Ordering::Relaxed),
            self.total_tokens_generated.load(Ordering::Relaxed),
            (self.step_duration_us_total.load(Ordering::Relaxed) as f64) / 1_000_000.0,
            self.step_count.load(Ordering::Relaxed),
            (self.last_step_duration_us.load(Ordering::Relaxed) as f64) / 1_000_000.0,
        )
    }
}

/// RAII guard：保证 inflight gauge 在任何退出路径（含提前返回）都会递减。
/// 注意：不能派生 `Clone`——clone 只复制 Arc 而不 `fetch_add`，Drop 却必
/// `fetch_sub`，会造成计数下溢（`AtomicU64` 绕回）。guard 应始终通过
/// `InflightGuard::new` 构造并保持单一实例。
pub(super) struct InflightGuard {
    pub(super) outcome: Arc<HttpRequestOutcome>,
}

impl InflightGuard {
    pub(super) fn new(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.inflight_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            outcome: HttpRequestOutcome::new(metrics),
        }
    }
}

/// 所有候选、handler 和 SSE 共用一个 HTTP 错误记录对象。
pub(super) struct HttpRequestOutcome {
    metrics: Arc<ServerMetrics>,
    error_recorded: AtomicBool,
}

impl HttpRequestOutcome {
    pub(super) fn new(metrics: &Arc<ServerMetrics>) -> Arc<Self> {
        Arc::new(Self {
            metrics: metrics.clone(),
            error_recorded: AtomicBool::new(false),
        })
    }

    pub(super) fn record_error(&self) {
        if !self.error_recorded.swap(true, Ordering::Relaxed) {
            self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn record_api_error(&self, error: &ApiError) {
        if !matches!(error, ApiError::Cancelled(_)) {
            self.record_error();
        }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.outcome
            .metrics
            .inflight_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// 提交给引擎循环的请求。
pub(super) struct Submission {
    pub(super) prompt: String,
    pub(super) params: GenerationParams,
    /// 回传准入回执，或准入阶段的错误。
    pub(super) admit: oneshot::Sender<Result<Admission, EngineError>>,
    /// 该请求的事件流（token 片段 + 终态）。
    pub(super) events: EventSender,
    /// handler 的 RequestGuard Drop 置位；owner 消失也视为取消。
    pub(super) cancel: watch::Receiver<bool>,
    pub(super) outcome: Arc<HttpRequestOutcome>,
}

/// handler 侧的请求所有权 guard：任何消费路径退出（事件 receiver drop、
/// SSE stream drop、unary future abort、n>1 部分准入失败时显式 drop）
/// 都在 Drop 中置位取消信号。
///
/// 对已到达终态的请求是**无害 no-op**：此时 waiter 已移除，
/// `cancel_by_request_id` 查无此项返回 false；request_id 不复用，无串扰。
pub(super) struct RequestGuard {
    pub(super) cancel: watch::Sender<bool>,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let _ = self.cancel.send(true);
    }
}

/// 引擎循环侧的每请求等待者：事件发送端 + 取消信号接收端。
pub(super) struct Waiter {
    pub(super) events: EventSender,
    pub(super) cancel: watch::Receiver<bool>,
    pub(super) delivery_error: Option<DeliveryError>,
    pub(super) outcome: Arc<HttpRequestOutcome>,
}

#[derive(Clone, Copy)]
pub(super) enum DeliveryError {
    SlowConsumer,
    Cancelled(CancellationReason),
}

impl DeliveryError {
    fn message(self) -> String {
        match self {
            Self::SlowConsumer => "slow consumer: event channel overflow".to_string(),
            Self::Cancelled(reason) => reason.to_string(),
        }
    }
}

pub(super) struct EventSender {
    pub(super) chunks: Option<mpsc::Sender<RequestEvent>>,
    pub(super) done: oneshot::Sender<CompletedRequest>,
}

pub(super) struct RequestEvents {
    pub(super) chunks: mpsc::Receiver<RequestEvent>,
    pub(super) done: Option<oneshot::Receiver<CompletedRequest>>,
    pub(super) completed: Option<CompletedRequest>,
}

pub(super) fn request_event_channel(capacity: usize) -> (EventSender, RequestEvents) {
    let (chunks_tx, chunks_rx) = mpsc::channel(capacity);
    let (done_tx, done_rx) = oneshot::channel();
    (
        EventSender {
            chunks: Some(chunks_tx),
            done: done_tx,
        },
        RequestEvents {
            chunks: chunks_rx,
            done: Some(done_rx),
            completed: None,
        },
    )
}

impl RequestEvents {
    pub(super) async fn recv(&mut self) -> Option<RequestEvent> {
        let completed = if let Some(done) = self.done.as_mut() {
            tokio::select! {
                biased;
                result = &mut *done => {
                    self.done = None;
                    result.ok()
                }
                chunk = self.chunks.recv() => {
                    if chunk.is_some() {
                        return chunk;
                    }
                    // 文本 EOF 不是终态；封口和发布 Done 可在不同 worker 上交错。
                    let result = done.await;
                    self.done = None;
                    result.ok()
                }
            }
        } else {
            self.completed.take()
        }?;

        // 失败优先；成功必须先交付全部排队文本，才能发布最终 usage。
        if completed.success {
            if let Some(chunk) = self.chunks.recv().await {
                self.completed = Some(completed);
                return Some(chunk);
            }
        }
        Some(RequestEvent::Done(completed))
    }
}

/// 引擎循环接受请求后返回的回执。
pub(super) struct Admission {
    pub(super) request_id: RequestId,
    /// 用真实 tokenizer 统计的 prompt token 数（用于精确的 usage 报告）。
    pub(super) prompt_tokens: usize,
}

/// 引擎循环推送给等待 handler 的每请求事件。
pub(super) enum RequestEvent {
    /// 文本及每个 token 在这段文本中的字节偏移和 logprob。
    Chunk(String, Vec<(usize, TokenLogprobs)>),
    /// 请求到达终态（成功、失败或取消）。
    Done(CompletedRequest),
}

// 同一步内每个请求只处理一次，因此同时释放的停止词候选片段连续出现。
// 一组片段只占一个队列槽，避免在消费者有机会被调度前触发背压。
pub(super) fn delivery_events(
    chunks: Vec<StepChunk>,
) -> impl Iterator<Item = (RequestId, RequestEvent)> {
    let mut chunks = chunks.into_iter().peekable();
    std::iter::from_fn(move || {
        let (id, mut text, lp) = chunks.next()?;
        let mut logprobs: Vec<_> = lp.into_iter().map(|lp| (0, lp)).collect();
        while let Some((_, piece, lp)) = chunks.next_if(|chunk| chunk.0 == id) {
            if let Some(lp) = lp {
                logprobs.push((text.len(), lp));
            }
            text.push_str(&piece);
        }
        Some((id, RequestEvent::Chunk(text, logprobs)))
    })
}

/// 把到达终态的请求路由给其等待者（Done 事件）；对端已断开时静默丢弃。
fn dispatch_completed(waiters: &mut HashMap<RequestId, Waiter>, completed: Vec<CompletedRequest>) {
    for mut completed in completed {
        if let Some(waiter) = waiters.remove(&completed.request_id) {
            if let Some(error) = waiter.delivery_error {
                completed.success = false;
                completed.error = Some(error.message());
                completed.cancellation = match error {
                    DeliveryError::SlowConsumer => None,
                    DeliveryError::Cancelled(reason) => Some(reason),
                };
                completed.finish_reason = None;
            }
            if !completed.success && completed.cancellation.is_none() {
                waiter.outcome.record_error();
            }
            // 成功终态到达时 chunks 已封口，消费者可有限地排空。
            drop(waiter.events.chunks);
            let _ = waiter.events.done.send(completed);
        }
    }
}

pub(super) struct AppState {
    pub(super) config: EngineConfig,
    pub(super) submit_tx: mpsc::Sender<Submission>,
    pub(super) shutdown_rx: watch::Receiver<bool>,
    pub(super) metrics: Arc<ServerMetrics>,
    pub(super) engine_metrics: Arc<SharedEngineMetrics>,
    pub(super) response_counter: Arc<AtomicU64>,
    /// 与引擎共享的分词器句柄，用于解码 logprobs 的 tokens 字段等。
    pub(super) tokenizer: Arc<dyn TokenizerTrait>,
}

impl AppState {
    pub(super) fn next_id(&self, prefix: &str) -> String {
        let value = self.response_counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{value}")
    }

    /// 向引擎循环提交请求，返回准入回执、事件流与请求所有权 guard。
    /// guard 必须在请求消费方存活期间持有；其 Drop 主动置位取消信号。
    pub(super) async fn submit(
        &self,
        prompt: &str,
        params: GenerationParams,
        streaming: bool,
        outcome: Arc<HttpRequestOutcome>,
    ) -> Result<(Admission, RequestEvents, RequestGuard), ApiError> {
        let (admit_tx, admit_rx) = oneshot::channel();
        let (mut events_tx, events_rx) =
            request_event_channel(self.config.event_channel_capacity as usize);
        if !streaming {
            events_tx.chunks = None;
        }
        let (cancel_tx, cancel_rx) = watch::channel(false);
        // guard 在 Submission 入队前创建：排队等待准入期间 client 断连，
        // guard Drop 同样置位，`admit_submission` 检出后跳过准入。
        let guard = RequestGuard { cancel: cancel_tx };
        self.submit_tx
            .send(Submission {
                prompt: prompt.to_string(),
                params,
                admit: admit_tx,
                events: events_tx,
                cancel: cancel_rx,
                outcome,
            })
            .await
            .map_err(|_| ApiError::internal("engine loop is not running"))?;
        let admission = admit_rx
            .await
            .map_err(|_| ApiError::internal("engine loop dropped the request"))??;
        Ok((admission, events_rx, guard))
    }

    /// 非流式生成：等待请求到达终态并返回完整结果。
    pub(super) async fn generate(
        &self,
        prompt: &str,
        params: GenerationParams,
        outcome: Arc<HttpRequestOutcome>,
    ) -> Result<GenerationResult, ApiError> {
        // _guard 覆盖整个等待窗口：future 被 abort（client 断连）或任何
        // 提前返回时 Drop 置位，引擎循环下一步检出并释放资源。
        let (admission, events, _guard) = self.submit(prompt, params, false, outcome).await?;
        let completed = events
            .done
            .expect("new submission has a terminal receiver")
            .await
            .map_err(|_| {
                ApiError::internal(format!(
                    "engine loop ended before request {} completed",
                    admission.request_id
                ))
            })?;
        generation_result(admission.prompt_tokens, completed)
    }
}

/// 检出每请求取消信号与 shutdown 广播，主动取消对应请求。
///
/// 真值或 sender 全部 drop 表示取消；仅版本变化（send(false)）不取消。
/// cancel 后请求立即进入 completed_requests，此时 has_pending_work 可能
/// 已为 false——必须当步排出 Done，否则下一轮循环阻塞在 `recv()` 上，
/// 终态事件滞留（shutdown 时 SSE 流悬挂）。
pub(super) fn cancel_flagged(
    engine: &mut InferenceEngine,
    waiters: &mut HashMap<RequestId, Waiter>,
    shutdown_rx: &watch::Receiver<bool>,
) {
    let shutdown = *shutdown_rx.borrow();
    let mut flagged: Vec<RequestId> = Vec::new();
    for (id, waiter) in waiters.iter() {
        if shutdown || *waiter.cancel.borrow() || waiter.cancel.has_changed().is_err() {
            flagged.push(*id);
        }
    }
    if flagged.is_empty() {
        return;
    }
    let reason = if shutdown {
        CancellationReason::ServerShutdown
    } else {
        CancellationReason::ClientDisconnected
    };
    for id in flagged {
        engine.cancel_request_with_reason(id, reason);
    }
    let completed = engine.collect_completed_requests();
    dispatch_completed(waiters, completed);
}

/// 后台引擎循环：引擎的唯一所有者。
///
/// 每一步之间清空提交队列（使调度器能看到并发请求并组批），并把每请求事件
/// 推送给对应 handler。所有提交端被丢弃（服务器关闭）时退出。
pub(super) async fn engine_loop(
    mut engine: InferenceEngine,
    mut submit_rx: mpsc::Receiver<Submission>,
    engine_metrics: Arc<SharedEngineMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
    // 保活 sender：与信号消费方同寿，通道不会因 router/handler 先析构
    // 而意外关闭（sender 全 drop → has_changed Err → 误判 shutdown）。
    _shutdown_keepalive: watch::Sender<bool>,
) {
    // request_id → 等待者（事件发送端 + 取消信号接收端）
    let mut waiters: HashMap<RequestId, Waiter> = HashMap::new();

    // 防死循环（B12 服务层）：pending 因 KV 预算/块不足而永远无法启动时，
    // has_pending_work() 恒真但每步空转（无序列执行、无完成排出、无在途序列）。
    // 连续 STALL_LIMIT 步无任何进展即判定卡死：把卡住的 pending 请求标记失败
    // 并排出（客户端拿到明确错误），而不是 100% CPU 忙等阻塞整个服务。
    // 与 InferenceEngine::run 的 STALL_LIMIT 语义一致（run 侧会同时兜底）。
    const STALL_LIMIT: u32 = 100;
    let mut idle_steps: u32 = 0;

    loop {
        if *shutdown_rx.borrow() {
            submit_rx.close();
            cancel_flagged(&mut engine, &mut waiters, &shutdown_rx);
            while let Some(submission) = submit_rx.recv().await {
                let _ = submission.admit.send(Err(EngineError::ShuttingDown));
            }
            engine_metrics.update(&engine.get_metrics());
            return;
        }
        // 空闲时阻塞等待首个提交，避免忙等。
        if !engine.has_pending_work() {
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => continue,
                submission = submit_rx.recv() => match submission {
                    Some(submission) => admit_submission(&mut engine, submission, &mut waiters),
                    None => return,
                }
            }
        }

        // 非阻塞地清空队列中所有提交，让调度器看到并发请求。
        while let Ok(submission) = submit_rx.try_recv() {
            admit_submission(&mut engine, submission, &mut waiters);
        }

        // 主动取消检出：guard drop（SSE 断开、unary abort、n>1 部分准入
        // 失败、排队期 owner 消失）或 shutdown 广播 → 当步取消并排出终态，
        // 不再依赖下一次 chunk 发送失败的偶然时点。
        cancel_flagged(&mut engine, &mut waiters, &shutdown_rx);

        let mut progressed = false;
        let had_work = engine.has_pending_work();
        let step_start = had_work.then(Instant::now);
        let step_result = engine.step_events();
        if let Some(started) = step_start {
            engine_metrics.record_step_duration(started.elapsed());
        }
        match step_result {
            Ok(events) => {
                let completed_len = events.completed.len();
                let chunks_len = events.chunks.len();
                let mut undeliverable: Vec<(RequestId, DeliveryError)> = Vec::new();
                for (request_id, event) in delivery_events(events.chunks) {
                    if let Some(waiter) = waiters.get_mut(&request_id) {
                        if let Some(tx) = &waiter.events.chunks {
                            if waiter.delivery_error.is_none() {
                                match tx.try_send(event) {
                                    Ok(()) => {}
                                    Err(mpsc::error::TrySendError::Full(_)) => {
                                        waiter.delivery_error = Some(DeliveryError::SlowConsumer);
                                        undeliverable
                                            .push((request_id, DeliveryError::SlowConsumer));
                                    }
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        let error = DeliveryError::Cancelled(
                                            CancellationReason::ClientDisconnected,
                                        );
                                        waiter.delivery_error = Some(error);
                                        undeliverable.push((request_id, error));
                                    }
                                }
                            }
                        }
                    }
                }
                for (request_id, error) in undeliverable {
                    match error {
                        DeliveryError::SlowConsumer => {
                            engine.fail_request(request_id, &error.message());
                        }
                        DeliveryError::Cancelled(reason) => {
                            engine.cancel_request_with_reason(request_id, reason);
                        }
                    }
                }
                dispatch_completed(&mut waiters, events.completed);
                // 取消后可能已无 pending work；必须当步派发，不能等待下一次提交。
                let cancelled = engine.collect_completed_requests();
                dispatch_completed(&mut waiters, cancelled);
                // 有请求到达终态、生成过 token 片段、或仍有序列在途（执行中）
                // 即视为有进展（后两者覆盖"解码 token 落到空文本"的边界）
                progressed = completed_len > 0
                    || chunks_len > 0
                    || engine.get_metrics().active_sequences > 0;
            }
            Err(err) => {
                // 可归属的序列已在 step_events 内被标记失败并经 Done 事件上报；
                // 此处仅记录无法归属的步骤级错误。
                log::error!("engine step failed: {err}");
            }
        }

        // 防死循环（B12 服务层）：连续 STALL_LIMIT 步无进展即判定卡死。
        // 把无法启动的 pending 请求标记失败并排出（客户端拿到明确错误），
        // 而不是无限忙等阻塞整个服务。
        if progressed {
            idle_steps = 0;
        } else {
            idle_steps += 1;
            if idle_steps >= STALL_LIMIT {
                log::error!(
                    "服务引擎连续 {STALL_LIMIT} 步无进展：pending 请求因 KV 预算/块不足 \
                     永远无法启动，将其标记失败并排出（避免忙等阻塞服务）"
                );
                engine.fail_pending_requests("request 因 KV 预算/块不足永远无法启动");
                // 立即把失败终态排出并路由：若留到下一轮，循环会在
                // has_pending_work()==false 时阻塞在 recv()，Done 事件将滞留。
                let stalled = engine.collect_completed_requests();
                dispatch_completed(&mut waiters, stalled);
                idle_steps = 0;
            }
        }

        // 每步结束后刷新引擎指标快照，供 /metrics 读取。
        engine_metrics.update(&engine.get_metrics());

        // 每步让出一次：生成循环本身没有 await 点，单线程 runtime 上
        // 会饿死 handler / SSE 流任务（首 token 永远到不了客户端）；
        // 多线程 runtime 上也避免独占 worker。
        tokio::task::yield_now().await;
    }
}

pub(super) fn admit_submission(
    engine: &mut InferenceEngine,
    submission: Submission,
    waiters: &mut HashMap<RequestId, Waiter>,
) {
    // owner 已在 submission 排队期间消失（guard Drop / cancel 置位 /
    // sender 全 drop）→ 跳过准入，省一次调度/KV 分配；admit 回执无人
    // 接收，静默丢弃。
    if *submission.cancel.borrow() || submission.cancel.has_changed().is_err() {
        return;
    }
    let result = engine
        .submit_request(&submission.prompt, submission.params)
        .map(|(request_id, prompt_tokens)| Admission {
            request_id,
            prompt_tokens,
        });
    if let Ok(admission) = &result {
        waiters.insert(
            admission.request_id,
            Waiter {
                events: submission.events,
                cancel: submission.cancel,
                delivery_error: None,
                outcome: submission.outcome,
            },
        );
    }
    let _ = submission.admit.send(result);
}

pub(super) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
