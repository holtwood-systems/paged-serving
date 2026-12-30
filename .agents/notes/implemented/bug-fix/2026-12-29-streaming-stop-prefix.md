# Agent Note: 交付流式文本前暂存可能命中停止词的后缀

Status: implemented

## Problem

输出 `AAB`、停止词为 `AB` 时，原有 SSE 已经交付 `AA`，最终文本却只有
`A`。最后一步的解码异常还可能被已入队的正常完成状态掩盖。
当多个 token 组成一个 UTF-8 字符时，解码器会暂时返回空片段。旧逻辑将
该步 logprob 一起丢弃。真实分词器下，6 个 token 只返回了 4 条概率。

## Decision

每个请求只解码一次新 token。在生成事件前，`StreamBuffer` 保留仍可能
组成 stop 的文本后缀及其完整片段、token 边界和 logprobs。其余片段
按原顺序交付。比如生成 `AAB` 且 stop 为 `AB` 时，第二个 A 必须等到
看到 B 才能确定是否交付。已发出的 SSE 内容无法撤回。

命中时只保留 stop 起点之前的完整解码片段。解码器可能在读到多个 token
后才输出一个字符，边界以增量解码时记录的累计 token 数为准。正常结束先
检查解码器尾部，再交付未命中的前缀。取消或失败时丢弃缓冲。

保留[增量扫描](../feature/2026-11-08-incremental-stop-scan.md)逐请求处理
新 token 的约束。缓冲放在解码之后、交付之前，因此只需一个解码器。
[同一步终态修正](2026-11-08-stop-at-max-tokens-boundary.md)仍由
scheduler 负责，解码失败只覆盖尚未派发的成功状态。

请求启用 logprobs 时，即使没有停止词，也要暂存还未输出字符的 token。
这些概率随下一段完整字符一起交付或截断。若生成正常结束，仍要交付
末尾没有可见文本的 token 概率。合并事件时记录每个片段的相对字节位置，
结合[候选的已发送长度](2026-11-08-streaming-logprobs-text-offset.md)
计算偏移。非流式格式化用同一种增量解码器计算偏移，保留子词间的空格。

同一个请求可能在一步内释放多个片段。服务层把这一组片段作为一个
[有界文本事件](../feature/2026-10-04-bounded-events-and-cancellation.md)
派发，保留原始 token 顺序与 logprobs。即使队列容量为 1，空队列也能
接收本步的整个增量。跨步未消费导致的队列溢出依然只终止慢消费者。

## Alternatives considered

- 第二个解码器能在输出解码器接收新 token 之前发现命中，但无法撤回更早发出的片段。
- 缓存整段输出能简化截断，但会让配置 stop 的请求直到终态才收到首段文本。
- 每个 token 单独解码便于按长度累加，却无法保留 WordPiece 的上下文空格和跨 token 的 UTF-8 字符。
- 立即交付空片段的概率可以更早报告生成进度，但若下一段完整字符命中
  停止词，已经交付的概率也需要撤回。

## Consequences

匹配中的后缀会推迟部分片段的交付。若 stop 从一个片段内部开始，按项目的
整 token 截断语义舍弃该片段。扫描和缓冲规模随停止词长度和解码片段大小增长。
取消时，已确认并发出的内容保持不变，暂存内容直接释放。

## Verification

`cargo test --locked --lib -- test_stop test_decoder_push_failure` 覆盖 Unicode、
WordPiece、未命中前缀、logprobs 顺序、取消和长度上限。HTTP 回归
`cargo test --locked --test server_integration test_streaming_honors_stop_sequences`
比较同一确定性输出在三种 stop 下的 SSE 和非流式响应。

`test_stop_prefix_flush_fits_one_empty_queue_slot_per_candidate` 把队列容量设为
1，检查单候选和双候选能否完整收到 `AAA`，且只收到一次结束事件。
`delivery_groups_only_one_requests_consecutive_logprobs` 检查合并后各请求
的 logprobs 边界和顺序。

`test_logprobs_follow_complete_characters_through_stop_and_eos` 检查跨 token
字符在命中 stop 和正常结束时的概率归属。
`logprob_offsets_include_wordpiece_spaces_and_delayed_characters` 验证空格和
延迟解码不会错移后续偏移。本地使用 Qwen2 分词器复查了 8 个多语言用例，
流式和非流式的 token 数、文本及概率记录均一致。

将组合场景放入默认 HTTP 回归 `test_byte_fallback_stream_matches_unary`。
用本地小词表将中文和 emoji 拆成 UTF-8 字节，固定输出序列。让 stop 前缀
一直保留到最后一轮，在每候选一个空队列槽的条件下，比较 SSE 和非流式的
文本、概率、字节偏移、终止原因和 usage。独立的慢消费者测试继续验证背压。
2026-12-30 该用例独立执行 100 次均通过。使用确定性执行器和本地测试
词表，不涉及真实模型或网络传输。
