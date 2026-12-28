use super::*;

fn test_args() -> Args {
    Args {
        base_url: "http://127.0.0.1:3000".to_string(),
        mode: "closed".to_string(),
        concurrency: 2,
        rate: 1.0,
        seed: None,
        dataset: "smoke.jsonl".to_string(),
        requests: 2,
        warmup_secs: 0,
        max_tokens: 8,
        timeout_secs: 10,
        out: "results/per_request.jsonl".to_string(),
        summary_out: None,
        tokenizer: None,
        engine: "paged-serving".to_string(),
        model: "test-model".to_string(),
        kv_metric_name: None,
        kv_sample_interval_ms: 500,
    }
}

fn successful_record(completion_tokens: Option<u32>) -> RequestRecord {
    RequestRecord {
        request_id: 0,
        measured_index: Some(0),
        scheduled_arrival_ms: None,
        dispatch_offset_ms: None,
        ok: true,
        error_class: None,
        error_detail: None,
        ttft_ms: Some(10.0),
        inter_chunk_latency_ms: vec![2.0, 3.0],
        duration_ms: 30.0,
        chunks: 3,
        completion_tokens,
        tokens_source: completion_tokens.map(|_| "usage".to_string()),
        finish_reason: Some("length".to_string()),
        prompt_tokens_meta: Some(4),
    }
}

fn failure_record_with(class: &str) -> RequestRecord {
    RequestRecord {
        request_id: 0,
        measured_index: Some(0),
        scheduled_arrival_ms: None,
        dispatch_offset_ms: None,
        ok: false,
        error_class: Some(class.to_string()),
        error_detail: Some("detail".to_string()),
        ttft_ms: None,
        inter_chunk_latency_ms: Vec::new(),
        duration_ms: 5.0,
        chunks: 0,
        completion_tokens: None,
        tokens_source: None,
        finish_reason: None,
        prompt_tokens_meta: None,
    }
}

// ---- 真实 HTTP/SSE 回归：本地一次性 server ----
// 单请求夹具用 std::net 直接控制原始字节，便于制造分帧、非法 UTF-8 和断流。

/// 读完一个 HTTP 请求（headers + Content-Length body）。若未消费请求体
/// 就提前写响应并关连接，client 可能先读到 RST 而非响应。
fn read_http_request(stream: &mut std::net::TcpStream) {
    use std::io::Read;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
        let Some(header_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_length: usize = headers
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(0);
        let body_end = header_end + 4 + content_length;
        while buf.len() < body_end {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        return;
    }
}

/// 启动一次性测试 server：accept 一个连接 → 读请求 → 执行 respond
/// （写完整响应，或模拟故障如不响应）。返回 (base_url, join)。
fn spawn_server(
    respond: impl FnOnce(&mut std::net::TcpStream) + Send + 'static,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test server");
    let port = listener.local_addr().unwrap().port();
    let join = std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        read_http_request(&mut stream);
        respond(&mut stream);
    });
    (format!("http://127.0.0.1:{port}"), join)
}

/// 最小 HTTP 响应。Connection: close 且不带长度 → body 以 EOF 结束，
/// 与 SSE 流式语义一致（服务端发完即关）。
fn http_response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut out =
        format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n")
            .into_bytes();
    out.extend_from_slice(body);
    out
}

/// LF 分隔的 SSE 响应体，每个元素一个 `data:` event。
fn sse_response(events: &[&str]) -> Vec<u8> {
    let mut body = Vec::new();
    for event in events {
        body.extend_from_slice(b"data: ");
        body.extend_from_slice(event.as_bytes());
        body.extend_from_slice(b"\n\n");
    }
    http_response("200 OK", "text/event-stream", &body)
}

fn test_entry() -> DatasetEntry {
    DatasetEntry {
        prompt: "hello".to_string(),
        prompt_tokens: Some(2),
    }
}

/// 对一次性 server 执行一次真实 run_request，返回聚合后的 record。
async fn run_against(response: Vec<u8>, mut args: Args) -> RequestRecord {
    run_against_with_tokenizer(response, &mut args, None).await
}

async fn run_against_with_tokenizer(
    response: Vec<u8>,
    args: &mut Args,
    tokenizer: Option<&Tokenizer>,
) -> RequestRecord {
    let (base_url, join) = spawn_server(move |stream| {
        use std::io::Write;
        let _ = stream.write_all(&response);
        let _ = stream.flush();
    });
    args.base_url = base_url;
    let rec = run_request(
        &reqwest::Client::new(),
        args,
        0,
        Some(0),
        &test_entry(),
        tokenizer,
    )
    .await;
    join.join().expect("test server thread");
    rec
}

async fn run_stalled_response(response: Vec<u8>) -> RequestRecord {
    let (release, released) = std::sync::mpsc::sync_channel(1);
    let (base_url, join) = spawn_server(move |stream| {
        use std::io::Write;
        stream.write_all(&response).unwrap();
        stream.flush().unwrap();
        released.recv_timeout(Duration::from_secs(5)).unwrap();
    });
    let mut args = test_args();
    args.base_url = base_url;
    args.timeout_secs = 1;
    let rec = run_request(
        &reqwest::Client::new(),
        &args,
        0,
        Some(0),
        &test_entry(),
        None,
    )
    .await;
    release.send(()).unwrap();
    join.join().expect("stalled test server thread");
    rec
}

#[tokio::test]
async fn run_request_success_with_usage_over_real_http() {
    let rec = run_against(
            sse_response(&[
                "{\"choices\":[{\"text\":\"Hel\",\"finish_reason\":null}]}",
                "{\"choices\":[{\"text\":\"lo\",\"finish_reason\":null}]}",
                "{\"choices\":[{\"text\":\"\",\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":7}}",
                "[DONE]",
            ]),
            test_args(),
        )
        .await;
    assert!(rec.ok, "unexpected failure: {:?}", rec.error_class);
    assert_eq!(rec.chunks, 2);
    assert_eq!(rec.completion_tokens, Some(7));
    assert_eq!(rec.tokens_source.as_deref(), Some("usage"));
    assert_eq!(rec.finish_reason.as_deref(), Some("stop"));
    assert!(rec.ttft_ms.is_some());
    assert_eq!(rec.inter_chunk_latency_ms.len(), 1);
    assert!(rec.error_class.is_none() && rec.error_detail.is_none());
}

#[tokio::test]
async fn run_request_accepts_crlf_sse_end_to_end() {
    let body = b"data: {\"choices\":[{\"text\":\"hi\",\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]\r\n\r\n";
    let rec = run_against(
        http_response("200 OK", "text/event-stream", body),
        test_args(),
    )
    .await;
    assert!(rec.ok, "unexpected failure: {:?}", rec.error_class);
    assert_eq!(rec.chunks, 1);
    assert_eq!(rec.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn run_request_handles_utf8_split_across_tcp_writes() {
    let (base_url, join) = spawn_server(|stream| {
        use std::io::Write;
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
        );
        // "你" = E4 BD A0；首字节单独发出，模拟网络 chunk 切在多字节
        // 字符中间。缓冲层若按到达边界解码会产生 protocol_error。
        let _ = stream.write_all(b"data: {\"choices\":[{\"text\":\"\xE4");
        let _ = stream.flush();
        std::thread::sleep(Duration::from_millis(30));
        let _ = stream.write_all(b"\xBD\xA0\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        let _ = stream.flush();
    });
    let mut args = test_args();
    args.base_url = base_url;
    let rec = run_request(
        &reqwest::Client::new(),
        &args,
        0,
        Some(0),
        &test_entry(),
        None,
    )
    .await;
    join.join().expect("test server thread");
    assert!(rec.ok, "split UTF-8 must not fail: {:?}", rec.error_class);
    assert_eq!(rec.chunks, 1);
}

#[tokio::test]
async fn run_request_classifies_http_error_statuses() {
    for (status, expected) in [
        ("429 Too Many Requests", "http_429"),
        ("400 Bad Request", "http_4xx"),
        ("500 Internal Server Error", "http_5xx"),
    ] {
        let rec = run_against(
            http_response(status, "application/json", b"{\"error\":\"x\"}"),
            test_args(),
        )
        .await;
        assert!(!rec.ok, "{status} must fail");
        assert_eq!(rec.error_class.as_deref(), Some(expected));
        assert!(
            rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()),
            "{expected} must keep non-empty detail"
        );
    }
}

#[tokio::test]
async fn run_request_classifies_connection_refused() {
    // 绑定后立即释放端口，得到确定性的"无监听者"地址。
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut args = test_args();
    args.base_url = format!("http://127.0.0.1:{port}");
    let rec = run_request(
        &reqwest::Client::new(),
        &args,
        0,
        Some(0),
        &test_entry(),
        None,
    )
    .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("connection"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_classifies_timeout() {
    let rec = run_stalled_response(Vec::new()).await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("timeout"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_classifies_timeout_after_headers_before_first_chunk() {
    let rec = run_stalled_response(http_response("200 OK", "text/event-stream", b"")).await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("timeout"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
    assert_eq!(rec.chunks, 0);
    assert!(rec.ttft_ms.is_none());
    assert!(rec.completion_tokens.is_none());
}

#[tokio::test]
async fn run_request_body_timeout_preserves_partial_output_without_success_metrics() {
    let rec = run_stalled_response(sse_response(&[
        r#"{"choices":[{"text":"A","finish_reason":null}]}"#,
        r#"{"choices":[{"text":"B","finish_reason":"length"}],"usage":{"completion_tokens":7}}"#,
    ]))
    .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("timeout"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
    assert_eq!(rec.chunks, 2);
    assert!(rec.ttft_ms.is_some());
    assert_eq!(rec.inter_chunk_latency_ms.len(), 1);
    assert_eq!(rec.completion_tokens, Some(7));
    assert_eq!(rec.tokens_source.as_deref(), Some("usage"));
    assert_eq!(rec.finish_reason.as_deref(), Some("length"));
    let summary = build_summary(&[rec], 2.0, &test_args());
    assert_eq!(summary.requests.success, 0);
    assert_eq!(summary.requests.failed, 1);
    assert_eq!(summary.errors.get("timeout"), Some(&1));
    assert_eq!(summary.ttft_ms.samples, 0);
    assert_eq!(summary.inter_chunk_latency_ms.samples, 0);
    assert_eq!(summary.tpot_ms.samples, 0);
    assert_eq!(summary.completion_tokens.total, 0);
    assert!(summary.throughput.output_tokens_per_second.is_none());
}

#[tokio::test]
async fn run_request_truncated_body_is_stream_error_not_timeout() {
    let rec = run_against(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 4096\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"text\":\"x\",\"finish_reason\":null}]}\n\n".to_vec(),
            test_args(),
        )
        .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("stream_error"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_classifies_invalid_json_as_protocol_error() {
    let rec = run_against(sse_response(&["{not json}", "[DONE]"]), test_args()).await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("protocol_error"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_rejects_malformed_completion_frames() {
    for payload in [
        r#"{}"#,
        r#"[]"#,
        r#"null"#,
        r#"42"#,
        r#""completion""#,
        r#"[[{"text":"A"}],null,null]"#,
        r#"{"choices":"A"}"#,
        r#"{"choices":[null]}"#,
        r#"{"choices":[{}]}"#,
        r#"{"choices":[{"text":42}]}"#,
        r#"{"choices":[{"text":null}]}"#,
        r#"{"choices":[{"text":"A","finish_reason":42}]}"#,
        r#"{"choices":[{"text":"A","index":1}]}"#,
        r#"{"choices":[{"text":"A","index":-1}]}"#,
        r#"{"choices":[{"text":"A"},{"text":"B"}]}"#,
        r#"{"choices":[["A",null,0]]}"#,
    ] {
        let rec = run_against(sse_response(&[payload, "[DONE]"]), test_args()).await;
        assert!(!rec.ok, "malformed frame accepted: {payload}");
        assert_eq!(
            rec.error_class.as_deref(),
            Some("protocol_error"),
            "{payload}"
        );
        assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
        assert_eq!(rec.chunks, 0, "invalid frame must not contribute text");
        assert!(rec.completion_tokens.is_none());
    }
}

#[tokio::test]
async fn run_request_rejects_invalid_usage_after_partial_output() {
    for usage in [
        r#"{"completion_tokens":-1}"#,
        r#"{"completion_tokens":1.5}"#,
        r#"{"completion_tokens":"3"}"#,
        r#"{"completion_tokens":4294967296}"#,
        r#"{"completion_tokens":null}"#,
        r#"{}"#,
        r#"[3]"#,
        r#""usage""#,
    ] {
        let invalid = format!(r#"{{"choices":[{{"text":"B"}}],"usage":{usage}}}"#);
        let rec = run_against(
            sse_response(&[r#"{"choices":[{"text":"A"}]}"#, &invalid, "[DONE]"]),
            test_args(),
        )
        .await;
        assert!(!rec.ok, "invalid usage accepted: {usage}");
        assert_eq!(rec.error_class.as_deref(), Some("protocol_error"));
        assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
        assert_eq!(rec.chunks, 1, "retain only the preceding valid frame");
        assert!(rec.ttft_ms.is_some());
        assert!(rec.completion_tokens.is_none());
    }
}

#[tokio::test]
async fn run_request_invalid_usage_is_not_hidden_by_tokenizer_fallback() {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(
            [("[UNK]".to_string(), 0), ("A".to_string(), 1)]
                .into_iter()
                .collect(),
        )
        .unk_token("[UNK]".to_string())
        .build()
        .unwrap();
    let tokenizer = Tokenizer::new(model);
    let rec = run_against_with_tokenizer(
        sse_response(&[
            r#"{"choices":[{"text":"A"}]}"#,
            r#"{"usage":{"completion_tokens":-1}}"#,
            "[DONE]",
        ]),
        &mut test_args(),
        Some(&tokenizer),
    )
    .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("protocol_error"));
    assert_eq!(rec.chunks, 1);
    assert_eq!(rec.completion_tokens, Some(1));
    assert_eq!(rec.tokens_source.as_deref(), Some("tokenizer_text"));
    let summary = build_summary(&[rec], 1.0, &test_args());
    assert_eq!(summary.requests.success, 0);
    assert_eq!(summary.errors.get("protocol_error"), Some(&1));
    assert_eq!(summary.ttft_ms.samples, 0);
    assert_eq!(summary.completion_tokens.total, 0);
    assert_eq!(summary.completion_tokens.known_requests, 0);
    assert!(summary.throughput.output_tokens_per_second.is_none());
}

#[tokio::test]
async fn run_request_rejects_duplicate_completion_fields() {
    for payload in [
        r#"{"choices":[],"choices":[{"text":"A"}]}"#,
        r#"{"choices":null,"choices":[{"text":"A"}]}"#,
        r#"{"usage":null,"usage":{"completion_tokens":3}}"#,
        r#"{"choices":[{"text":"A","text":"B"}]}"#,
        r#"{"choices":[{"text":"A","finish_reason":null,"finish_reason":"stop"}]}"#,
        r#"{"choices":[{"text":"A","index":0,"index":0}]}"#,
        r#"{"usage":{"completion_tokens":3,"completion_tokens":3}}"#,
        r#"{"usage":{"completion_tokens":3,"completion_\u0074okens":4}}"#,
        r#"{"error":null,"error":{"message":"backend failure"}}"#,
        r#"{"error":{"message":"first","message":"second"}}"#,
    ] {
        let rec = run_against(sse_response(&[payload, "[DONE]"]), test_args()).await;
        assert!(!rec.ok, "duplicate field accepted: {payload}");
        assert_eq!(
            rec.error_class.as_deref(),
            Some("protocol_error"),
            "{payload}"
        );
        assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
        assert_eq!(rec.chunks, 0);
        assert!(rec.completion_tokens.is_none());
    }
}

#[tokio::test]
async fn run_request_requires_completion_before_done() {
    for events in [vec!["[DONE]"], vec![r#"{"choices":[]}"#, "[DONE]"]] {
        let rec = run_against(sse_response(&events), test_args()).await;
        assert!(!rec.ok, "DONE alone is not a completion");
        assert_eq!(rec.error_class.as_deref(), Some("protocol_error"));
        assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
        assert_eq!(rec.chunks, 0);
        assert!(rec.ttft_ms.is_none());
    }
}

#[tokio::test]
async fn run_request_accepts_usage_only_and_zero_tokens() {
    for payload in [
        r#"{"choices":[],"usage":{"completion_tokens":0}}"#,
        r#"{"usage":{"completion_tokens":0}}"#,
        r#"{"choices":[{"text":"","index":0,"finish_reason":"stop"}],"usage":{"completion_tokens":0}}"#,
    ] {
        let rec = run_against(sse_response(&[payload, "[DONE]"]), test_args()).await;
        assert!(rec.ok, "valid zero output rejected: {payload}");
        assert_eq!(rec.completion_tokens, Some(0));
        assert_eq!(rec.tokens_source.as_deref(), Some("usage"));
        assert_eq!(rec.chunks, 0);
        assert!(rec.ttft_ms.is_none());
        let summary = build_summary(&[rec], 1.0, &test_args());
        assert_eq!(summary.requests.success, 1);
        assert_eq!(summary.completion_tokens.coverage_pct, 100.0);
        assert_eq!(summary.throughput.output_tokens_per_second, Some(0.0));
    }
}

#[tokio::test]
async fn run_request_accepts_extensions_and_empty_completion() {
    for text in ["A", ""] {
        let payload = serde_json::json!({
            "id":"provider-id", "object":"text_completion", "metadata":{"custom":true},
            "choices":[{"text":text, "index":0, "finish_reason":"stop", "logprobs":null}],
            "usage":null,
        })
        .to_string();
        let rec = run_against(
            sse_response(&[r#"{"choices":[]}"#, &payload, "[DONE]"]),
            test_args(),
        )
        .await;
        assert!(rec.ok, "valid extension/empty text rejected: {text}");
        assert_eq!(rec.chunks, u32::from(!text.is_empty()));
        assert_eq!(rec.finish_reason.as_deref(), Some("stop"));
        assert!(rec.completion_tokens.is_none());
    }
}

#[tokio::test]
async fn run_request_rejects_malformed_error_frames() {
    for payload in [
        r#"{"error":{}}"#,
        r#"{"error":{"message":42}}"#,
        r#"{"error":{"message":""}}"#,
        r#"{"error":["backend failure"]}"#,
    ] {
        let rec = run_against(sse_response(&[payload, "[DONE]"]), test_args()).await;
        assert!(!rec.ok);
        assert_eq!(
            rec.error_class.as_deref(),
            Some("protocol_error"),
            "{payload}"
        );
        assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
    }
}

#[tokio::test]
async fn run_request_classifies_invalid_utf8_as_protocol_error() {
    let mut body = b"data: ".to_vec();
    body.extend_from_slice(&[0xFF, 0xFE]);
    body.extend_from_slice(b"\n\n");
    let rec = run_against(
        http_response("200 OK", "text/event-stream", &body),
        test_args(),
    )
    .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("protocol_error"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_classifies_error_frame_as_stream_error() {
    for message in ["engine overloaded", "backend timeout"] {
        let error = serde_json::json!({"error": {"message": message}}).to_string();
        let rec = run_against(
            sse_response(&[
                "{\"choices\":[{\"text\":\"x\",\"finish_reason\":null}]}",
                &error,
                "[DONE]",
            ]),
            test_args(),
        )
        .await;
        assert!(!rec.ok);
        assert_eq!(rec.error_class.as_deref(), Some("stream_error"));
        assert_eq!(rec.error_detail.as_deref(), Some(message));
    }
}

#[tokio::test]
async fn run_request_classifies_missing_done_as_failure() {
    let rec = run_against(
        sse_response(&["{\"choices\":[{\"text\":\"x\",\"finish_reason\":null}]}"]),
        test_args(),
    )
    .await;
    assert!(!rec.ok);
    assert_eq!(rec.error_class.as_deref(), Some("no_done"));
    assert!(rec.error_detail.as_deref().is_some_and(|d| !d.is_empty()));
}

#[tokio::test]
async fn run_request_without_usage_leaves_token_count_unknown() {
    let rec = run_against(
        sse_response(&[
            "{\"choices\":[{\"text\":\"hi\",\"finish_reason\":\"stop\"}]}",
            "[DONE]",
        ]),
        test_args(),
    )
    .await;
    assert!(rec.ok);
    // 无 usage 且无 tokenizer → token 数未知，coverage 不完整时汇总层
    // 不得产出 tok/s。
    assert_eq!(rec.completion_tokens, None);
    assert_eq!(rec.tokens_source, None);
    let summary = build_summary(&[rec], 1.0, &test_args());
    assert_eq!(summary.requests.success, 1);
    assert_eq!(summary.completion_tokens.known_requests, 0);
    assert_eq!(summary.completion_tokens.coverage_pct, 0.0);
    assert!(summary.throughput.output_tokens_per_second.is_none());
}

#[test]
fn summary_excludes_warmup_records() {
    let args = test_args();
    let measured = successful_record(Some(4));
    let mut warmup = successful_record(Some(4));
    warmup.measured_index = None;
    let summary = build_summary(&[measured, warmup], 1.0, &args);
    assert_eq!(summary.requests.total, 1);
    assert_eq!(summary.requests.success, 1);
    assert_eq!(summary.completion_tokens.known_requests, 1);
    assert_eq!(summary.completion_tokens.total, 4);
}

#[test]
fn summary_aggregates_error_classes() {
    let args = test_args();
    let summary = build_summary(
        &[
            failure_record_with("no_done"),
            failure_record_with("no_done"),
            failure_record_with("http_429"),
        ],
        1.0,
        &args,
    );
    assert_eq!(summary.requests.total, 3);
    assert_eq!(summary.requests.failed, 3);
    assert_eq!(summary.requests.success, 0);
    assert_eq!(summary.errors.get("no_done"), Some(&2));
    assert_eq!(summary.errors.get("http_429"), Some(&1));
}

#[test]
fn sse_parser_waits_for_complete_utf8_event_and_accepts_crlf() {
    let event = "data: {\"text\":\"你\"}\r\n\r\n".as_bytes();
    let split = event.iter().position(|byte| *byte >= 0x80).unwrap() + 1;
    let mut buffer = event[..split].to_vec();
    assert!(take_sse_data(&mut buffer).unwrap().is_none());

    buffer.extend_from_slice(&event[split..]);
    assert_eq!(
        take_sse_data(&mut buffer).unwrap().as_deref(),
        Some("{\"text\":\"你\"}")
    );
    assert!(buffer.is_empty());
}

#[test]
fn sse_parser_joins_multiple_data_lines() {
    let mut buffer = b"event: message\ndata: first\ndata: second\n\n".to_vec();
    assert_eq!(
        take_sse_data(&mut buffer).unwrap().as_deref(),
        Some("first\nsecond")
    );
}

#[test]
fn token_throughput_requires_complete_successful_request_coverage() {
    let args = test_args();
    let partial = build_summary(
        &[successful_record(Some(4)), successful_record(None)],
        1.0,
        &args,
    );
    assert_eq!(partial.completion_tokens.known_requests, 1);
    assert_eq!(partial.completion_tokens.coverage_pct, 50.0);
    assert!(partial.throughput.output_tokens_per_second.is_none());

    let complete = build_summary(
        &[successful_record(Some(4)), successful_record(Some(6))],
        2.0,
        &args,
    );
    assert_eq!(complete.throughput.output_tokens_per_second, Some(5.0));
    assert_eq!(complete.tpot_ms.samples, 2);
}

#[test]
fn summary_defaults_to_request_record_directory() {
    assert_eq!(
        default_summary_path("results/run/per_request.jsonl"),
        PathBuf::from("results/run/summary.json")
    );
    assert_eq!(
        default_summary_path("per_request.jsonl"),
        PathBuf::from("summary.json")
    );
}

#[test]
fn seeded_poisson_intervals_are_reproducible() {
    let mut first = StdRng::seed_from_u64(42);
    let mut second = StdRng::seed_from_u64(42);
    let first_intervals: Vec<f64> = (0..4)
        .map(|_| poisson_interval_secs(&mut first, 0.64))
        .collect();
    let second_intervals: Vec<f64> = (0..4)
        .map(|_| poisson_interval_secs(&mut second, 0.64))
        .collect();

    assert_eq!(first_intervals, second_intervals);
    assert!(first_intervals.iter().all(|interval| *interval > 0.0));
}

#[test]
fn extract_metric_value_matches_exact_unlabeled_line() {
    let text = "# HELP paged_engine_kv_utilization doc\n\
            # TYPE paged_engine_kv_utilization gauge\n\
            paged_engine_kv_utilization 0.42\n\
            other_metric 1\n";
    assert_eq!(
        extract_metric_value(text, "paged_engine_kv_utilization"),
        Some(0.42)
    );
    assert_eq!(extract_metric_value(text, "other_metric"), Some(1.0));
    assert_eq!(extract_metric_value(text, "absent"), None);
    // 带标签行不匹配：多序列语义不明，按缺失处理
    let labeled = "paged_engine_kv_utilization{shard=\"0\"} 0.5\n";
    assert_eq!(
        extract_metric_value(labeled, "paged_engine_kv_utilization"),
        None
    );
    assert_eq!(extract_metric_value("m abc\n", "m"), None);
}

#[test]
fn kv_series_path_strips_jsonl_extension() {
    assert_eq!(
        kv_series_path("out/per_request.jsonl"),
        Path::new("out").join("per_request.kv_series.jsonl")
    );
    assert_eq!(
        kv_series_path("per_request.jsonl"),
        Path::new("").join("per_request.kv_series.jsonl")
    );
}

#[tokio::test]
async fn kv_sampler_records_series_and_counts_missing_metric() {
    use axum::{routing::get, Router};
    // mode 0：暴露指标；mode 1：200 但指标缺失
    let mode = Arc::new(AtomicUsize::new(0));
    let mode_handler = mode.clone();
    let app = Router::new().route(
        "/metrics",
        get(move || {
            let mode = mode_handler.clone();
            async move {
                match mode.load(Ordering::Relaxed) {
                    0 => "paged_engine_kv_utilization 0.5\n".to_string(),
                    _ => "# HELP other\nunrelated 1\n".to_string(),
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let counters = KvSamplerCounters::default();
    let start = Instant::now();
    let handle = tokio::spawn(sample_kv_metrics(
        reqwest::Client::new(),
        KvSamplerConfig {
            base_url: format!("http://{addr}"),
            metric_name: "paged_engine_kv_utilization".to_string(),
            interval: Duration::from_millis(20),
            poll_timeout: Duration::from_secs(2),
        },
        stop_rx,
        counters.clone(),
        start,
    ));
    tokio::time::sleep(Duration::from_millis(110)).await;
    mode.store(1, Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(70)).await;
    let _ = stop_tx.send(true);
    handle.await.unwrap();

    let samples = counters.series.lock().unwrap();
    assert!(
        samples.len() >= 3,
        "20ms 间隔跑 110ms 至少 3 个样本，实际 {}",
        samples.len()
    );
    assert!(samples.iter().all(|s| s.value == 0.5));
    assert!(samples.iter().all(|s| s.t_ms >= 0.0));
    assert!(
        counters.missing_polls.load(Ordering::Relaxed) >= 1,
        "指标缺失期应计数 missing"
    );
    assert_eq!(
        counters.failed_polls.load(Ordering::Relaxed),
        0,
        "服务在线不应有传输失败"
    );
}

#[tokio::test]
async fn kv_sampler_counts_transport_failures() {
    // bind 后立即释放得到一个关闭端口，连接必然失败
    let addr = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    };
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let counters = KvSamplerCounters::default();
    let start = Instant::now();
    let handle = tokio::spawn(sample_kv_metrics(
        reqwest::Client::new(),
        KvSamplerConfig {
            base_url: format!("http://{addr}"),
            metric_name: "paged_engine_kv_utilization".to_string(),
            interval: Duration::from_millis(20),
            poll_timeout: Duration::from_secs(2),
        },
        stop_rx,
        counters.clone(),
        start,
    ));
    tokio::time::sleep(Duration::from_millis(70)).await;
    let _ = stop_tx.send(true);
    handle.await.unwrap();

    assert!(
        counters.failed_polls.load(Ordering::Relaxed) >= 1,
        "关闭端口应计入传输失败"
    );
    assert!(counters.series.lock().unwrap().is_empty());
    assert_eq!(counters.missing_polls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn kv_sampler_times_out_stalled_metrics_and_cancels_promptly() {
    use axum::{routing::get, Router};
    let app = Router::new().route(
        "/metrics",
        get(|| async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            "paged_engine_kv_utilization 0.5\n"
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let counters = KvSamplerCounters::default();
    let start = Instant::now();
    let handle = tokio::spawn(sample_kv_metrics(
        reqwest::Client::new(),
        KvSamplerConfig {
            base_url: format!("http://{addr}"),
            metric_name: "paged_engine_kv_utilization".to_string(),
            interval: Duration::from_secs(10),
            poll_timeout: Duration::from_millis(40),
        },
        stop_rx,
        counters.clone(),
        start,
    ));
    // 首 tick 立即触发请求，40ms 超时后计为传输失败
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        counters.failed_polls.load(Ordering::Relaxed) >= 1,
        "卡死的 /metrics 必须在单次超时后计入 failed_polls"
    );
    // 即使采样间隔长达 10s，发送停机信号也应立即退出，不得等到下一个 tick
    let stop_at = Instant::now();
    let _ = stop_tx.send(true);
    handle.await.unwrap();
    assert!(
        stop_at.elapsed() < Duration::from_millis(300),
        "停机信号应立即中断采样器，实际耗时 {:?}",
        stop_at.elapsed()
    );
}

#[test]
fn kv_utilization_summary_writes_series_and_stats() {
    let dir = std::env::temp_dir().join(format!(
        "loadgen-kv-test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut args = test_args();
    args.out = dir.join("per_request.jsonl").to_string_lossy().into_owned();
    args.kv_metric_name = Some("paged_engine_kv_utilization".to_string());

    let state = new_kv_sampling_state("paged_engine_kv_utilization".to_string());
    {
        let mut series = state.counters.series.lock().unwrap();
        series.push(KvSample {
            t_ms: 0.0,
            value: 0.1,
        });
        series.push(KvSample {
            t_ms: 500.0,
            value: 0.9,
        });
        series.push(KvSample {
            t_ms: 1000.0,
            value: 0.5,
        });
    }
    state.counters.failed_polls.fetch_add(2, Ordering::Relaxed);
    state.counters.missing_polls.fetch_add(1, Ordering::Relaxed);

    let summary = build_kv_utilization_summary(&state, &args).unwrap();
    assert_eq!(summary.samples, 3);
    assert_eq!(summary.failed_polls, 2);
    assert_eq!(summary.missing_metric_polls, 1);
    assert_eq!(summary.max, Some(0.9));
    assert!((summary.mean.unwrap() - 0.5).abs() < 1e-9);
    // 只记录相对文件名，不泄露宿主绝对目录
    assert_eq!(summary.series_path, "per_request.kv_series.jsonl");

    // 原始序列落盘在 per_request 同目录，逐行可解析且保持采样顺序
    let body = std::fs::read_to_string(kv_series_path(&args.out)).unwrap();
    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), 3);
    let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first["t_ms"], 0.0);
    assert_eq!(first["value"], 0.1);
    let _ = std::fs::remove_dir_all(&dir);
}
