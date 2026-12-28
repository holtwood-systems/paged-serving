//! Serving 压测客户端（loadgen）：对 OpenAI 兼容 `/v1/completions`（SSE 流式）
//! 端点做可复现负载实验。
//!
//! 面向 paged-serving / llama-server / vLLM 使用统一采集口径；各后端仍须
//! 协议 canary 与等价工作量验证（见 `benchmarks/serving/methodology.md`）。
//!
//! # 负载模型
//! - `--mode closed`：闭环饱和——固定 `--concurrency` 个并发槽，一个请求完成
//!   立即补发下一个。测最大吞吐与尾延迟。
//! - `--mode poisson`：开环泊松——按 `--rate` req/s 的指数间隔到达，请求独立
//!   并发。测 SLO 曲线（TTFT p95 vs 到达率）。
//!
//! # 指标口径（客户端侧）
//! - TTFT：请求开始发送 → 首个**非空文本** SSE chunk 的墙钟。空文本 chunk
//!   （如部分服务器的前导帧）不计，口径是用户可观察到的首段文本延迟。
//! - inter-chunk latency：相邻非空文本 chunk 的到达间隔。SSE chunk 不保证
//!   一一对应 token，因此该指标不会冒充 ITL；没有 token 级时间戳时 ITL 不可得。
//! - completion_tokens：优先取最终帧 `usage.completion_tokens`；缺失且显式提供
//!   `--tokenizer` 时，按完整输出文本重新分词（记录为 `tokenizer_text`）。绝不以
//!   chunk 数冒充 token 数。
//! - 失败归类：timeout / http_429 / http_4xx / http_5xx / connection /
//!   stream_error（SSE 读取或服务端 error）/ protocol_error（非法 SSE/JSON）/
//!   no_done（流提前结束）。
//!
//! # 输出
//! - `--out` 指定 per_request.jsonl（每行一条请求记录）；
//! - 与逐请求文件同目录写 `summary.json`，它是墙钟窗口、分位和吞吐的权威汇总；
//! - stdout 打印同口径的人类可读摘要。
//!
//! # 示例
//! ```bash
//! cargo run --release --bin loadgen -- \
//!   --base-url http://127.0.0.1:3000 --mode closed --concurrency 4 \
//!   --dataset benchmarks/serving/datasets/synth/work.jsonl \
//!   --requests 64 --warmup-secs 30 --max-tokens 128 \
//!   --out benchmarks/serving/results/run1/per_request.jsonl
//! ```

use clap::Parser;
use futures_util::StreamExt;
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "OpenAI 兼容 serving 端点压测客户端（闭环/泊松双模式）")]
struct Args {
    /// 目标服务 base URL，如 http://127.0.0.1:3000
    #[arg(long)]
    base_url: String,

    /// 负载模式：closed（闭环饱和）| poisson（开环泊松到达）
    #[arg(long, default_value = "closed")]
    mode: String,

    /// 闭环并发槽数（closed 模式）
    #[arg(long, default_value_t = 1)]
    concurrency: usize,

    /// 平均到达率 req/s（poisson 模式）
    #[arg(long, default_value_t = 1.0)]
    rate: f64,

    /// Poisson 到达间隔的随机种子；省略时生成随机种子并写入 summary.json
    #[arg(long)]
    seed: Option<u64>,

    /// 数据集文件（jsonl，每行 {"prompt": "...", "prompt_tokens": 可选}）
    #[arg(long)]
    dataset: String,

    /// 测量窗口内总请求数（warmup 不计入）
    #[arg(long, default_value_t = 64)]
    requests: usize,

    /// warmup 秒数：以相同负载形态运行并丢弃结果（0 = 跳过）
    #[arg(long, default_value_t = 30)]
    warmup_secs: u64,

    /// 每请求生成 token 上限
    #[arg(long, default_value_t = 128)]
    max_tokens: u32,

    /// 单请求超时（秒）
    #[arg(long, default_value_t = 120)]
    timeout_secs: u64,

    /// per_request.jsonl 输出路径
    #[arg(long, default_value = "per_request.jsonl")]
    out: String,

    /// summary.json 输出路径；缺省时写到 --out 同目录
    #[arg(long)]
    summary_out: Option<String>,

    /// 可选 tokenizer.json；仅在服务端未返回 usage 时统计完整输出文本 token 数
    #[arg(long)]
    tokenizer: Option<String>,

    /// 被测引擎标签，只写入 summary.json，不参与请求路由
    #[arg(long, default_value = "unknown")]
    engine: String,

    /// model 字段（透传给 API，不影响路由）
    #[arg(long, default_value = "paged-serving")]
    model: String,

    /// 启用服务端 KV 利用率采样：从 {base-url}/metrics 定时解析该指标名
    /// （如 paged_engine_kv_utilization）。缺省不采样——loadgen 是跨引擎工具，
    /// 传入即断言被测端暴露该指标，此时缺失本身计为异常。
    #[arg(long)]
    kv_metric_name: Option<String>,

    /// KV 利用率采样间隔（毫秒）
    #[arg(long, default_value_t = 500)]
    kv_sample_interval_ms: u64,
}

#[derive(Deserialize, Clone)]
struct DatasetEntry {
    prompt: String,
    /// 离线 tokenize 的 prompt token 数（元数据，仅用于报表核对）
    #[serde(default)]
    prompt_tokens: Option<u32>,
}

// flatten 保留 JSON 对象表示并忽略 provider 扩展；不接受 struct 的数组表示。
#[derive(Deserialize)]
struct CompletionFrame {
    choices: Option<Vec<CompletionChoice>>,
    usage: Option<CompletionUsage>,
    error: Option<CompletionStreamError>,
    #[serde(flatten)]
    _extensions: serde::de::IgnoredAny,
}

#[derive(Deserialize)]
struct CompletionChoice {
    text: String,
    finish_reason: Option<String>,
    index: Option<u32>,
    #[serde(flatten)]
    _extensions: serde::de::IgnoredAny,
}

#[derive(Deserialize)]
struct CompletionUsage {
    completion_tokens: u32,
    #[serde(flatten)]
    _extensions: serde::de::IgnoredAny,
}

#[derive(Deserialize)]
struct CompletionStreamError {
    message: String,
    #[serde(flatten)]
    _extensions: serde::de::IgnoredAny,
}

#[derive(Serialize, Clone)]
struct RequestRecord {
    request_id: usize,
    /// 测量窗口内序号（warmup 请求为 null）
    measured_index: Option<usize>,
    /// Poisson 计划到达时间，相对测量起点；closed/warmup 为 null。
    scheduled_arrival_ms: Option<f64>,
    /// 实际开始执行请求的时间，相对测量起点；不是服务端/网络到达时间。
    dispatch_offset_ms: Option<f64>,
    ok: bool,
    error_class: Option<String>,
    /// 错误详情（stream_error 的服务端消息等；聚合统计仍用 error_class）
    error_detail: Option<String>,
    ttft_ms: Option<f64>,
    /// 相邻非空 SSE 文本 chunk 的到达间隔；不是 token 级 ITL。
    inter_chunk_latency_ms: Vec<f64>,
    duration_ms: f64,
    /// 非空文本 chunk 数
    chunks: u32,
    completion_tokens: Option<u32>,
    /// completion_tokens 来源："usage" | "tokenizer_text"
    tokens_source: Option<String>,
    finish_reason: Option<String>,
    prompt_tokens_meta: Option<u32>,
}

#[derive(Serialize)]
struct MetricSummary {
    samples: usize,
    p50: Option<f64>,
    p95: Option<f64>,
    p99: Option<f64>,
}

#[derive(Serialize)]
struct RequestSummary {
    total: usize,
    success: usize,
    failed: usize,
    success_rate_pct: f64,
}

#[derive(Serialize)]
struct TokenSummary {
    known_requests: usize,
    successful_requests: usize,
    coverage_pct: f64,
    total: u64,
    source_counts: BTreeMap<String, usize>,
}

#[derive(Serialize)]
struct ThroughputSummary {
    output_tokens_per_second: Option<f64>,
    successful_requests_per_second: f64,
}

#[derive(Serialize)]
struct RunConfigSummary {
    engine: String,
    mode: String,
    base_url: String,
    model: String,
    dataset: String,
    requests: usize,
    concurrency: Option<usize>,
    rate: Option<f64>,
    /// 实际用于 Poisson 指数间隔的随机种子；closed 模式为 null。
    arrival_seed: Option<u64>,
    /// 新测量窗口从 seed 重置 RNG，并使用累积绝对 deadline；closed 为 null。
    arrival_schedule: Option<&'static str>,
    max_tokens: u32,
    warmup_secs: u64,
    timeout_secs: u64,
    tokenizer: Option<String>,
}

/// KV 利用率单点样本：相对测量起点的毫秒时间戳与瞬时值。
#[derive(Serialize)]
struct KvSample {
    t_ms: f64,
    value: f64,
}

/// KV 利用率采样汇总。三类结果分别计数：成功解析样本数、传输层失败
/// （连接失败/非 200/响应体读取失败）、200 但指标缺失——后者在 opt-in
/// 语义下意味着服务端回归，不能与传输失败混为一谈。
#[derive(Serialize)]
struct KvUtilizationSummary {
    metric_name: String,
    sample_interval_ms: u64,
    samples: usize,
    failed_polls: usize,
    missing_metric_polls: usize,
    mean: Option<f64>,
    max: Option<f64>,
    p95: Option<f64>,
    /// 原始序列文件路径（kv_series.jsonl）；统计可重算，原始序列不可再生。
    series_path: String,
}

#[derive(Serialize)]
struct RunSummary {
    schema_version: u32,
    config: RunConfigSummary,
    measurement_wall_secs: f64,
    requests: RequestSummary,
    ttft_ms: MetricSummary,
    inter_chunk_latency_ms: MetricSummary,
    /// 标准 ITL 需要 token 级时间戳；普通 OpenAI SSE 不提供该信息。
    itl_ms: Option<MetricSummary>,
    tpot_ms: MetricSummary,
    completion_tokens: TokenSummary,
    throughput: ThroughputSummary,
    errors: BTreeMap<String, usize>,
    /// schema v1 可选扩展：仅在 --kv-metric-name 启用采样时存在；
    /// 历史记录缺字段按未采集解释，禁止回填。
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_utilization: Option<KvUtilizationSummary>,
}

fn failure_record(
    request_id: usize,
    measured_index: Option<usize>,
    error_class: &str,
    error_detail: Option<String>,
    started_at: Instant,
    prompt_tokens_meta: Option<u32>,
) -> RequestRecord {
    RequestRecord {
        request_id,
        measured_index,
        scheduled_arrival_ms: None,
        dispatch_offset_ms: None,
        ok: false,
        error_class: Some(error_class.to_string()),
        error_detail,
        ttft_ms: None,
        inter_chunk_latency_ms: Vec::new(),
        duration_ms: started_at.elapsed().as_secs_f64() * 1000.0,
        chunks: 0,
        completion_tokens: None,
        tokens_source: None,
        finish_reason: None,
        prompt_tokens_meta,
    }
}

/// 从字节缓冲区取出一个完整 SSE event 的 data 载荷。
///
/// 同时支持 LF 与 CRLF 分隔，并在完整 event 到齐后才做 UTF-8 解码，避免网络
/// chunk 恰好切在多字节字符中间时产生替换字符。
fn take_sse_data(buffer: &mut Vec<u8>) -> Result<Option<String>, std::str::Utf8Error> {
    let lf = buffer
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|pos| (pos, 2));
    let crlf = buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| (pos, 4));
    let Some((pos, delimiter_len)) = [lf, crlf].into_iter().flatten().min_by_key(|(pos, _)| *pos)
    else {
        return Ok(None);
    };

    let consumed: Vec<u8> = buffer.drain(..pos + delimiter_len).collect();
    let event = std::str::from_utf8(&consumed[..pos])?;
    let data = event
        .lines()
        .filter_map(|line| {
            line.trim_end_matches('\r')
                .strip_prefix("data:")
                .map(str::trim_start)
        })
        .collect::<Vec<_>>()
        .join("\n");
    Ok(Some(data))
}

/// 单请求执行：发送流式 completions 请求，逐 chunk 打时间戳。
async fn run_request(
    client: &reqwest::Client,
    args: &Args,
    request_id: usize,
    measured_index: Option<usize>,
    entry: &DatasetEntry,
    output_tokenizer: Option<&Tokenizer>,
) -> RequestRecord {
    let body = serde_json::json!({
        "model": args.model,
        "prompt": entry.prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": true,
    });

    let t_start = Instant::now();
    let resp = client
        .post(format!(
            "{}/v1/completions",
            args.base_url.trim_end_matches('/')
        ))
        .json(&body)
        .timeout(Duration::from_secs(args.timeout_secs))
        .send()
        .await;

    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            let class = if e.is_timeout() {
                "timeout"
            } else {
                "connection"
            };
            return failure_record(
                request_id,
                measured_index,
                class,
                Some(e.to_string()),
                t_start,
                entry.prompt_tokens,
            );
        }
    };

    let status = resp.status();
    if !status.is_success() {
        let class = match status.as_u16() {
            429 => "http_429",
            400..=499 => "http_4xx",
            _ => "http_5xx",
        };
        return failure_record(
            request_id,
            measured_index,
            class,
            Some(format!("HTTP {status}")),
            t_start,
            entry.prompt_tokens,
        );
    }

    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    let mut chunk_times: Vec<Instant> = Vec::new();
    let mut output_text = String::new();
    let mut completion_tokens: Option<u32> = None;
    let mut finish_reason: Option<String> = None;
    let mut stream_failure: Option<(String, String)> = None;
    let mut saw_done = false;
    let mut saw_completion = false;

    'outer: while let Some(item) = stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                let class = if e.is_timeout() {
                    "timeout"
                } else {
                    "stream_error"
                };
                stream_failure = Some((class.to_string(), format!("stream read error: {e}")));
                break;
            }
        };
        buf.extend_from_slice(&bytes);

        // SSE event 可能跨多个网络 chunk；仅解析已完整到达的 event。
        loop {
            let payload = match take_sse_data(&mut buf) {
                Ok(Some(payload)) => payload,
                Ok(None) => break,
                Err(e) => {
                    stream_failure = Some((
                        "protocol_error".to_string(),
                        format!("SSE event is not valid UTF-8: {e}"),
                    ));
                    break 'outer;
                }
            };
            if payload.is_empty() {
                continue;
            }
            if payload == "[DONE]" {
                saw_done = true;
                break 'outer;
            }
            let frame = match serde_json::from_str::<CompletionFrame>(&payload) {
                Ok(value) => value,
                Err(e) => {
                    stream_failure = Some((
                        "protocol_error".to_string(),
                        format!("invalid completions SSE data: {e}"),
                    ));
                    break 'outer;
                }
            };
            if let Some(err) = frame.error {
                stream_failure = Some(if err.message.is_empty() {
                    (
                        "protocol_error".to_string(),
                        "empty message in SSE error".to_string(),
                    )
                } else {
                    ("stream_error".to_string(), err.message)
                });
                break 'outer;
            }
            if frame.choices.is_none() && frame.usage.is_none() {
                stream_failure = Some((
                    "protocol_error".to_string(),
                    "SSE data contains neither choices nor usage".to_string(),
                ));
                break 'outer;
            }
            let choices = frame.choices.unwrap_or_default();
            if choices.len() > 1
                || choices
                    .first()
                    .is_some_and(|c| c.index.is_some_and(|i| i != 0))
            {
                stream_failure = Some((
                    "protocol_error".to_string(),
                    "expected a single completion candidate with index 0".to_string(),
                ));
                break 'outer;
            }
            saw_completion |= !choices.is_empty() || frame.usage.is_some();
            if let Some(usage) = frame.usage {
                completion_tokens = Some(usage.completion_tokens);
            }
            if let Some(choice) = choices.into_iter().next() {
                if let Some(fr) = choice.finish_reason {
                    if !fr.is_empty() {
                        finish_reason = Some(fr);
                    }
                }
                if !choice.text.is_empty() {
                    chunk_times.push(Instant::now());
                    output_text.push_str(&choice.text);
                }
            }
        }
    }

    let duration_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // 失败归类：流内 error > 无 [DONE]（即使已收到部分 chunk 也判失败，
    // 成功率口径不掺水）> 空 completion > 正常
    let (ok, error_class, error_detail) = if let Some((class, message)) = &stream_failure {
        (false, Some(class.clone()), Some(message.clone()))
    } else if !saw_done {
        (
            false,
            Some("no_done".to_string()),
            Some("SSE stream ended without [DONE]".to_string()),
        )
    } else if !saw_completion {
        (
            false,
            Some("protocol_error".to_string()),
            Some("SSE stream has [DONE] but no completion choice or usage".to_string()),
        )
    } else {
        (true, None, None)
    };

    let ttft_ms = chunk_times
        .first()
        .map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0);
    let inter_chunk_latency_ms: Vec<f64> = chunk_times
        .windows(2)
        .map(|w| (w[1].duration_since(w[0])).as_secs_f64() * 1000.0)
        .collect();

    let (tokens, tokens_source) = match completion_tokens {
        Some(ct) => (Some(ct), Some("usage".to_string())),
        None => output_tokenizer
            .and_then(|tokenizer| tokenizer.encode(output_text.as_str(), false).ok())
            .and_then(|encoding| u32::try_from(encoding.len()).ok())
            .map(|count| (Some(count), Some("tokenizer_text".to_string())))
            .unwrap_or((None, None)),
    };

    RequestRecord {
        request_id,
        measured_index,
        scheduled_arrival_ms: None,
        dispatch_offset_ms: None,
        ok,
        error_class,
        error_detail,
        ttft_ms,
        inter_chunk_latency_ms,
        duration_ms,
        chunks: chunk_times.len() as u32,
        completion_tokens: tokens,
        tokens_source,
        finish_reason,
        prompt_tokens_meta: entry.prompt_tokens,
    }
}

fn load_dataset(path: &str) -> Result<Vec<DatasetEntry>, String> {
    let content = std::fs::read_to_string(path).map_err(|e| format!("读取数据集失败: {e}"))?;
    let mut entries = Vec::new();
    for (i, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let entry: DatasetEntry = serde_json::from_str(line)
            .map_err(|e| format!("数据集第 {} 行解析失败: {e}", i + 1))?;
        entries.push(entry);
    }
    if entries.is_empty() {
        return Err("数据集为空".to_string());
    }
    Ok(entries)
}

fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    // 最近秩法（与评测口径一致，避免插值引入的歧义）
    let idx = ((p / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    Some(sorted[idx.min(sorted.len() - 1)])
}

fn metric_summary(mut values: Vec<f64>) -> MetricSummary {
    values.sort_by(f64::total_cmp);
    MetricSummary {
        samples: values.len(),
        p50: percentile(&values, 50.0),
        p95: percentile(&values, 95.0),
        p99: percentile(&values, 99.0),
    }
}

fn poisson_interval_secs(rng: &mut impl Rng, rate: f64) -> f64 {
    -(1.0 - rng.gen::<f64>()).ln() / rate
}

fn build_summary(records: &[RequestRecord], wall_secs: f64, args: &Args) -> RunSummary {
    // warmup 记录（measured_index = null）不进正式 summary。main 本就不会把
    // warmup 结果 push 进 records，这里把该不变量固化在聚合入口，防止未来
    // 调用方误传。
    let measured: Vec<&RequestRecord> = records
        .iter()
        .filter(|r| r.measured_index.is_some())
        .collect();
    let total = measured.len();
    let ok_records: Vec<&RequestRecord> = measured.iter().copied().filter(|r| r.ok).collect();
    let ok = ok_records.len();

    let ttfts = ok_records.iter().filter_map(|r| r.ttft_ms).collect();
    let inter_chunk_latencies = ok_records
        .iter()
        .flat_map(|r| r.inter_chunk_latency_ms.iter().copied())
        .collect();
    // 逐请求 TPOT：(duration - ttft) / (tokens - 1)
    let tpots = ok_records
        .iter()
        .filter_map(|r| {
            let tokens = r.completion_tokens.unwrap_or(0);
            match (r.ttft_ms, tokens > 1) {
                (Some(ttft), true) => Some((r.duration_ms - ttft) / (tokens as f64 - 1.0)),
                _ => None,
            }
        })
        .collect();

    let known_token_records: Vec<&RequestRecord> = ok_records
        .iter()
        .copied()
        .filter(|r| r.completion_tokens.is_some())
        .collect();
    let total_tokens: u64 = known_token_records
        .iter()
        .map(|r| u64::from(r.completion_tokens.unwrap_or(0)))
        .sum();
    let mut source_counts = BTreeMap::new();
    for record in &known_token_records {
        if let Some(source) = &record.tokens_source {
            *source_counts.entry(source.clone()).or_insert(0) += 1;
        }
    }

    // 失败归类计数
    let mut error_counts: BTreeMap<String, usize> = Default::default();
    for r in measured.iter().filter(|r| !r.ok) {
        *error_counts
            .entry(r.error_class.clone().unwrap_or_else(|| "unknown".into()))
            .or_insert(0) += 1;
    }

    let token_coverage_pct = if ok > 0 {
        100.0 * known_token_records.len() as f64 / ok as f64
    } else {
        0.0
    };
    let output_tokens_per_second = if wall_secs > 0.0 && ok > 0 && known_token_records.len() == ok {
        Some(total_tokens as f64 / wall_secs)
    } else {
        None
    };

    RunSummary {
        schema_version: 1,
        config: RunConfigSummary {
            engine: args.engine.clone(),
            mode: args.mode.clone(),
            base_url: args.base_url.clone(),
            model: args.model.clone(),
            dataset: args.dataset.clone(),
            requests: args.requests,
            concurrency: (args.mode == "closed").then_some(args.concurrency),
            rate: (args.mode == "poisson").then_some(args.rate),
            arrival_seed: (args.mode == "poisson").then_some(args.seed).flatten(),
            arrival_schedule: (args.mode == "poisson").then_some("absolute_deadline_seed_reset"),
            max_tokens: args.max_tokens,
            warmup_secs: args.warmup_secs,
            timeout_secs: args.timeout_secs,
            tokenizer: args.tokenizer.clone(),
        },
        measurement_wall_secs: wall_secs,
        requests: RequestSummary {
            total,
            success: ok,
            failed: total - ok,
            success_rate_pct: if total > 0 {
                100.0 * ok as f64 / total as f64
            } else {
                0.0
            },
        },
        ttft_ms: metric_summary(ttfts),
        inter_chunk_latency_ms: metric_summary(inter_chunk_latencies),
        itl_ms: None,
        tpot_ms: metric_summary(tpots),
        completion_tokens: TokenSummary {
            known_requests: known_token_records.len(),
            successful_requests: ok,
            coverage_pct: token_coverage_pct,
            total: total_tokens,
            source_counts,
        },
        throughput: ThroughputSummary {
            output_tokens_per_second,
            successful_requests_per_second: if wall_secs > 0.0 {
                ok as f64 / wall_secs
            } else {
                0.0
            },
        },
        errors: error_counts,
        kv_utilization: None,
    }
}

/// 从 Prometheus 文本中精确提取无标签指标值。
/// 只匹配首 token 与指标名完全相等的行；带标签的 `name{...}` 行不匹配
/// （多序列语义不明，paged_engine_kv_utilization 本身无标签）。
fn extract_metric_value(text: &str, metric_name: &str) -> Option<f64> {
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        if parts.next() == Some(metric_name) {
            return parts.next().and_then(|v| v.parse::<f64>().ok());
        }
    }
    None
}

/// KV 利用率采样单次 `/metrics` 请求超时：防止服务端高负载卡死时拖挂整个 loadgen 退出。
const KV_POLL_TIMEOUT: Duration = Duration::from_secs(2);

struct KvSamplerConfig {
    base_url: String,
    metric_name: String,
    interval: Duration,
    poll_timeout: Duration,
}

#[derive(Clone, Default)]
struct KvSamplerCounters {
    series: Arc<std::sync::Mutex<Vec<KvSample>>>,
    failed_polls: Arc<AtomicUsize>,
    missing_polls: Arc<AtomicUsize>,
}

/// 测量窗口内后台采样 /metrics 的任务。采样器只观察不参与负载：
/// 任何失败仅计数，不使 run 失败（沉默的采样缺口比显式零样本更危险）。
/// 单次拉取受 `poll_timeout` 限制，停机通过 `stop_rx` 立即中断，避免压测结束后挂起。
async fn sample_kv_metrics(
    client: reqwest::Client,
    cfg: KvSamplerConfig,
    mut stop_rx: tokio::sync::watch::Receiver<bool>,
    counters: KvSamplerCounters,
    start: Instant,
) {
    let url = format!("{}/metrics", cfg.base_url.trim_end_matches('/'));
    let interval = cfg.interval.max(Duration::from_millis(1));
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            res = stop_rx.changed() => {
                if res.is_err() || *stop_rx.borrow() {
                    break;
                }
                continue;
            }
            _ = ticker.tick() => {}
        }
        if *stop_rx.borrow() {
            break;
        }
        let poll = async {
            match client.get(&url).timeout(cfg.poll_timeout).send().await {
                Ok(resp) if resp.status().is_success() => match resp.text().await {
                    Ok(text) => match extract_metric_value(&text, &cfg.metric_name) {
                        Some(value) => counters.series.lock().unwrap().push(KvSample {
                            t_ms: start.elapsed().as_secs_f64() * 1000.0,
                            value,
                        }),
                        None => {
                            counters.missing_polls.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                    Err(_) => {
                        counters.failed_polls.fetch_add(1, Ordering::Relaxed);
                    }
                },
                _ => {
                    counters.failed_polls.fetch_add(1, Ordering::Relaxed);
                }
            }
        };
        tokio::select! {
            biased;
            res = stop_rx.changed() => {
                if res.is_err() || *stop_rx.borrow() {
                    break;
                }
            }
            _ = poll => {}
        }
    }
}

/// KV 采样共享状态；main 在 opt-in 时构造，两个负载模式分支复用。
struct KvSamplingState {
    metric_name: String,
    stop_tx: tokio::sync::watch::Sender<bool>,
    counters: KvSamplerCounters,
}

fn new_kv_sampling_state(metric_name: String) -> KvSamplingState {
    let (stop_tx, _) = tokio::sync::watch::channel(false);
    KvSamplingState {
        metric_name,
        stop_tx,
        counters: KvSamplerCounters::default(),
    }
}

fn spawn_kv_sampler(
    state: &KvSamplingState,
    client: &reqwest::Client,
    args: &Args,
    measure_start: Instant,
) -> tokio::task::JoinHandle<()> {
    let cfg = KvSamplerConfig {
        base_url: args.base_url.clone(),
        metric_name: state.metric_name.clone(),
        interval: Duration::from_millis(args.kv_sample_interval_ms),
        poll_timeout: KV_POLL_TIMEOUT,
    };
    tokio::spawn(sample_kv_metrics(
        client.clone(),
        cfg,
        state.stop_tx.subscribe(),
        state.counters.clone(),
        measure_start,
    ))
}

/// per_request.jsonl → per_request.kv_series.jsonl（去扩展名后拼接）。
fn kv_series_path(request_path: &str) -> PathBuf {
    let path = Path::new(request_path);
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.parent()
        .unwrap_or_else(|| Path::new(""))
        .join(format!("{stem}.kv_series.jsonl"))
}

fn write_kv_series(path: &Path, samples: &[KvSample]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::new();
    for sample in samples {
        out.push_str(&serde_json::to_string(sample)?);
        out.push('\n');
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn build_kv_utilization_summary(
    state: &KvSamplingState,
    args: &Args,
) -> Result<KvUtilizationSummary, Box<dyn std::error::Error>> {
    let samples = state.counters.series.lock().unwrap();
    let series_file = kv_series_path(&args.out);
    write_kv_series(&series_file, &samples)?;
    let mut values: Vec<f64> = samples.iter().map(|s| s.value).collect();
    values.sort_by(f64::total_cmp);
    // 汇总中只记录相对文件名（同目录相邻），避免归档 summary.json 泄露本机绝对路径。
    let series_path = series_file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| series_file.to_string_lossy().into_owned());
    Ok(KvUtilizationSummary {
        metric_name: state.metric_name.clone(),
        sample_interval_ms: args.kv_sample_interval_ms,
        samples: values.len(),
        failed_polls: state.counters.failed_polls.load(Ordering::Relaxed),
        missing_metric_polls: state.counters.missing_polls.load(Ordering::Relaxed),
        mean: (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64),
        max: values.last().copied(),
        p95: percentile(&values, 95.0),
        series_path,
    })
}

fn print_summary(summary: &RunSummary) {
    let fmt = |v: Option<f64>| v.map(|x| format!("{x:.2}")).unwrap_or_else(|| "-".into());
    let fmt_metric = |metric: &MetricSummary| {
        format!(
            "{} / {} / {}（n={}）",
            fmt(metric.p50),
            fmt(metric.p95),
            fmt(metric.p99),
            metric.samples
        )
    };

    println!("=== loadgen 汇总 ===");
    println!(
        "引擎: {} | 模式: {} | 目标: {}",
        summary.config.engine, summary.config.mode, summary.config.base_url
    );
    println!(
        "请求: {}（成功 {}，成功率 {:.2}%）| 测量窗口: {:.3}s",
        summary.requests.total,
        summary.requests.success,
        summary.requests.success_rate_pct,
        summary.measurement_wall_secs
    );
    if !summary.errors.is_empty() {
        let errs: Vec<String> = summary
            .errors
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("失败归类: {}", errs.join(", "));
    }
    println!("TTFT ms p50/p95/p99: {}", fmt_metric(&summary.ttft_ms));
    println!(
        "chunk 间隔 ms p50/p95/p99: {}（不是 ITL）",
        fmt_metric(&summary.inter_chunk_latency_ms)
    );
    println!("ITL ms: -（协议未提供 token 级时间戳）");
    println!("TPOT ms p50/p95/p99: {}", fmt_metric(&summary.tpot_ms));
    println!(
        "token 计数覆盖: {}/{}（{:.2}%）",
        summary.completion_tokens.known_requests,
        summary.completion_tokens.successful_requests,
        summary.completion_tokens.coverage_pct
    );
    match summary.throughput.output_tokens_per_second {
        Some(tokens_per_second) => println!(
            "吞吐: {tokens_per_second:.1} tok/s | {:.2} req/s",
            summary.throughput.successful_requests_per_second
        ),
        None => println!(
            "吞吐: tok/s 不可用（token 计数覆盖不足）| {:.2} req/s",
            summary.throughput.successful_requests_per_second
        ),
    }
    if let Some(kv) = &summary.kv_utilization {
        println!(
            "KV 利用率 mean/max/p95: {} / {} / {}（n={}，传输失败 {}，指标缺失 {}）",
            fmt(kv.mean),
            fmt(kv.max),
            fmt(kv.p95),
            kv.samples,
            kv.failed_polls,
            kv.missing_metric_polls
        );
    }
}

fn default_summary_path(request_path: &str) -> PathBuf {
    Path::new(request_path)
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join("summary.json")
}

fn write_summary(path: &Path, summary: &RunSummary) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut output = serde_json::to_string_pretty(summary)?;
    output.push('\n');
    std::fs::write(path, output)?;
    println!("权威汇总已写入: {}", path.display());
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = Args::parse();
    env_logger::init();

    if args.mode != "closed" && args.mode != "poisson" {
        eprintln!("--mode 必须是 closed 或 poisson");
        std::process::exit(2);
    }
    if args.mode == "closed" && args.concurrency == 0 {
        eprintln!("closed 模式 --concurrency 必须 >= 1");
        std::process::exit(2);
    }
    if args.mode == "poisson" && (!args.rate.is_finite() || args.rate <= 0.0) {
        eprintln!("poisson 模式 --rate 必须是有限正数");
        std::process::exit(2);
    }
    if args.requests == 0 {
        eprintln!("--requests 必须 >= 1");
        std::process::exit(2);
    }
    if args.max_tokens == 0 {
        eprintln!("--max-tokens 必须 >= 1");
        std::process::exit(2);
    }
    if args.timeout_secs == 0 {
        eprintln!("--timeout-secs 必须 >= 1");
        std::process::exit(2);
    }
    if args
        .kv_metric_name
        .as_deref()
        .is_some_and(|name| name.trim().is_empty())
    {
        eprintln!("--kv-metric-name 不能为空");
        std::process::exit(2);
    }
    if args.kv_metric_name.is_some() && args.kv_sample_interval_ms == 0 {
        eprintln!("--kv-sample-interval-ms 必须 >= 1");
        std::process::exit(2);
    }
    if args.mode == "poisson" && args.seed.is_none() {
        args.seed = Some(rand::random());
    }

    let dataset = load_dataset(&args.dataset)?;
    let output_tokenizer = match &args.tokenizer {
        Some(path) => Some(Arc::new(Tokenizer::from_file(path).map_err(|e| {
            std::io::Error::other(format!("加载 tokenizer 失败（{path}）: {e}"))
        })?)),
        None => None,
    };
    println!(
        "数据集: {} 条 | 模式: {} | 并发/速率: {} | 测量请求数: {} | warmup: {}s",
        dataset.len(),
        args.mode,
        if args.mode == "closed" {
            args.concurrency.to_string()
        } else {
            format!("{} req/s", args.rate)
        },
        args.requests,
        args.warmup_secs
    );
    if let Some(seed) = (args.mode == "poisson").then_some(args.seed).flatten() {
        println!("Poisson arrival seed: {seed}");
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(args.concurrency.max(16))
        .build()?;

    let args = Arc::new(args);
    let dataset = Arc::new(dataset);
    let records: Arc<std::sync::Mutex<Vec<RequestRecord>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let next_id = Arc::new(AtomicUsize::new(0));

    // 取下一个数据集条目（环绕）；返回 (全局请求 id, 条目)。
    let pick =
        |next_id: &Arc<AtomicUsize>, dataset: &Arc<Vec<DatasetEntry>>, index: Option<usize>| {
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            (id, dataset[index.unwrap_or(id) % dataset.len()].clone())
        };

    let measured_count = Arc::new(AtomicUsize::new(0));

    // KV 利用率采样为 opt-in：传入 --kv-metric-name 即断言被测端暴露该指标。
    let kv_sampling = args.kv_metric_name.clone().map(new_kv_sampling_state);
    let mut kv_handle: Option<tokio::task::JoinHandle<()>> = None;

    let wall = if args.mode == "closed" {
        // warmup 阶段：闭环跑 warmup_secs，结果丢弃。
        if args.warmup_secs > 0 {
            let stop = Arc::new(AtomicBool::new(false));
            let mut warmup_handles = Vec::new();
            for _ in 0..args.concurrency {
                let (client, args, dataset, next_id, stop, output_tokenizer) = (
                    client.clone(),
                    args.clone(),
                    dataset.clone(),
                    next_id.clone(),
                    stop.clone(),
                    output_tokenizer.clone(),
                );
                warmup_handles.push(tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        let (id, entry) = pick(&next_id, &dataset, None);
                        let rec = run_request(
                            &client,
                            &args,
                            id,
                            None,
                            &entry,
                            output_tokenizer.as_deref(),
                        )
                        .await;
                        if !rec.ok {
                            log::warn!("warmup 请求 {id} 失败: {:?}", rec.error_class);
                        }
                    }
                }));
            }
            tokio::time::sleep(Duration::from_secs(args.warmup_secs)).await;
            stop.store(true, Ordering::Relaxed);
            for h in warmup_handles {
                h.await?;
            }
            println!("warmup 完成（{}s），开始测量窗口", args.warmup_secs);
        }
        let measure_start = Instant::now();
        if let Some(state) = &kv_sampling {
            kv_handle = Some(spawn_kv_sampler(state, &client, &args, measure_start));
        }

        // 测量阶段：闭环直到完成 args.requests 个请求。
        let mut handles = Vec::new();
        for _ in 0..args.concurrency {
            let (client, args, dataset, next_id, records, measured_count, output_tokenizer) = (
                client.clone(),
                args.clone(),
                dataset.clone(),
                next_id.clone(),
                records.clone(),
                measured_count.clone(),
                output_tokenizer.clone(),
            );
            handles.push(tokio::spawn(async move {
                loop {
                    let idx = measured_count.fetch_add(1, Ordering::Relaxed);
                    if idx >= args.requests {
                        break;
                    }
                    let (id, entry) = pick(&next_id, &dataset, Some(idx));
                    let dispatch_offset_ms = measure_start.elapsed().as_secs_f64() * 1000.0;
                    let mut rec = run_request(
                        &client,
                        &args,
                        id,
                        Some(idx),
                        &entry,
                        output_tokenizer.as_deref(),
                    )
                    .await;
                    rec.dispatch_offset_ms = Some(dispatch_offset_ms);
                    records.lock().unwrap().push(rec);
                }
            }));
        }
        for h in handles {
            h.await?;
        }
        measure_start.elapsed().as_secs_f64()
    } else {
        // poisson 模式：指数间隔到达；warmup 期间同样到达但丢弃。
        let seed = args.seed.expect("poisson mode always has an arrival seed");
        let mut rng = StdRng::seed_from_u64(seed);
        let mut warmup_handles: Vec<tokio::task::JoinHandle<RequestRecord>> = Vec::new();
        let mut handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();
        let mut issued = 0usize;

        // 先发射 warmup 流量（不计入 issued 上限）。
        if args.warmup_secs > 0 {
            let warmup_until = Instant::now() + Duration::from_secs(args.warmup_secs);
            let mut arrival_at = Instant::now();
            while Instant::now() < warmup_until {
                let dt = poisson_interval_secs(&mut rng, args.rate);
                arrival_at += Duration::from_secs_f64(dt);
                if arrival_at >= warmup_until {
                    tokio::time::sleep_until(warmup_until.into()).await;
                    break;
                }
                tokio::time::sleep_until(arrival_at.into()).await;
                if Instant::now() >= warmup_until {
                    break;
                }
                let (id, entry) = pick(&next_id, &dataset, None);
                let (client, args, output_tokenizer) =
                    (client.clone(), args.clone(), output_tokenizer.clone());
                warmup_handles.push(tokio::spawn(async move {
                    run_request(
                        &client,
                        &args,
                        id,
                        None,
                        &entry,
                        output_tokenizer.as_deref(),
                    )
                    .await
                }));
            }
            for h in warmup_handles {
                h.await?; // warmup 结果丢弃，执行任务失败则退出。
            }
            println!("warmup 完成（{}s），开始测量窗口", args.warmup_secs);
        }
        let measure_start = Instant::now();
        if let Some(state) = &kv_sampling {
            kv_handle = Some(spawn_kv_sampler(state, &client, &args, measure_start));
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let mut scheduled_offset = Duration::ZERO;

        while issued < args.requests {
            let dt = poisson_interval_secs(&mut rng, args.rate);
            scheduled_offset += Duration::from_secs_f64(dt);
            tokio::time::sleep_until((measure_start + scheduled_offset).into()).await;
            let idx = issued;
            let (id, entry) = pick(&next_id, &dataset, Some(idx));
            issued += 1;
            let (client, args, records, output_tokenizer) = (
                client.clone(),
                args.clone(),
                records.clone(),
                output_tokenizer.clone(),
            );
            handles.push(tokio::spawn(async move {
                let dispatch_offset_ms = measure_start.elapsed().as_secs_f64() * 1000.0;
                let mut rec = run_request(
                    &client,
                    &args,
                    id,
                    Some(idx),
                    &entry,
                    output_tokenizer.as_deref(),
                )
                .await;
                rec.scheduled_arrival_ms = Some(scheduled_offset.as_secs_f64() * 1000.0);
                rec.dispatch_offset_ms = Some(dispatch_offset_ms);
                records.lock().unwrap().push(rec);
            }));
        }
        for h in handles {
            h.await?;
        }
        measure_start.elapsed().as_secs_f64()
    };

    // 测量窗口结束：立即通知采样器停止并落盘原始序列。采样异常不影响 run 成败。
    if let Some(state) = &kv_sampling {
        let _ = state.stop_tx.send(true);
    }
    if let Some(handle) = kv_handle {
        handle.await?;
    }
    let kv_utilization = match &kv_sampling {
        Some(state) => Some(build_kv_utilization_summary(state, &args)?),
        None => None,
    };

    let recs = finalize_records(&records);
    write_records(&args.out, &recs)?;
    let mut summary = build_summary(&recs, wall, &args);
    summary.kv_utilization = kv_utilization;
    let summary_path = args
        .summary_out
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| default_summary_path(&args.out));
    write_summary(&summary_path, &summary)?;
    print_summary(&summary);

    Ok(())
}

/// 按测量窗口序号排序后取出全部记录。
fn finalize_records(records: &Arc<std::sync::Mutex<Vec<RequestRecord>>>) -> Vec<RequestRecord> {
    let mut g = records.lock().unwrap();
    g.sort_by_key(|r| r.measured_index);
    (*g).clone()
}

fn write_records(path: &str, records: &[RequestRecord]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::new();
    for r in records {
        out.push_str(&serde_json::to_string(r)?);
        out.push('\n');
    }
    std::fs::write(path, out)?;
    println!("逐请求记录已写入: {path}（{} 条）", records.len());
    Ok(())
}

#[cfg(test)]
#[path = "loadgen/tests.rs"]
mod tests;
