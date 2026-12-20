# Agent Note: server.rs 按服务层职责拆分模块

Status: implemented

## Problem

`src/server.rs` 约 3k 行，其中约 1k 行是内联单元测试，剩余生产代码仍同时
承担五类职责：引擎提交/取消与事件投递、OpenAI wire 类型与错误信封、HTTP
路由与请求校验、SSE payload/fan-in、chat prompt template。这些职责已经
在单文件内形成连续边界，但任何一次 SSE、准入或 wire 格式修改都要求读者
在 3k 行中重建依赖图；内联测试又进一步放大跳转成本。

## Decision

把 `src/server.rs` 改成薄父模块，生产代码按现有边界拆到
`src/server/` 子模块：

1. `admission.rs`：提交队列、请求事件通道、取消/慢消费者投递、后台
   `engine_loop`、服务与引擎指标、`AppState`。
2. `openai_types.rs`：OpenAI 兼容请求/响应 wire 类型、错误信封、
   `logprobs` 输出形状、内部 `GenerationResult` 与请求参数解析类型。
3. `http_api.rs`：router 构造、健康/就绪/metrics 路由、completion/chat
   handler、非流式响应、请求准备与参数校验。
4. `sse.rs`：SSE payload、单候选与多候选 fan-in 流。
5. `templates.rs`：Simple/Qwen2 chat prompt template。
6. `server/tests.rs`：原内联单元测试整体迁移，继续以 `pub(super)` 可见性
   测试服务层内部契约；不把任何类型扩大为 crate 公开 API。

拆分是机械结构改动：不改变路由、JSON 形状、SSE 帧顺序、取消/指标语义、
公共 re-export（`create_router*`）或 feature gate。子模块依赖方向为
`openai_types`/`templates` ← `admission` ← `sse` ← `http_api`；`http_api`
是唯一组装 router 的模块。

## Alternatives considered

- **保持单文件** — 零 diff、零回归风险；但 3k 行文件已经混合五类边界，
  后续修改的阅读和 review 成本持续存在，否决。
- **把测试按主题分散进各子模块** — 每类测试能直接访问私有字段；但大量
  取消/SSE 测试天然跨 admission、sse、metrics 与 wire 类型，分散后仍需
  扩大可见性且失去现有回归序列的整体性，否决。
- **把内部类型改成 `pub(crate)` 供测试访问** — 少写可见性限定；但会把
  服务层私有契约泄露到整个 crate，扩大未来误用面，否决。
- **进一步拆出 metrics/state 小模块** — 依赖方向更纯；但当前指标、请求
  guard 与准入生命周期强耦合，再拆只增加文件数，不降低理解成本，否决。

## Consequences

- **收益**：生产代码按职责可定位；SSE、准入与 wire schema 可以独立阅读；
  公共 API 不变，集成测试仍走同一路由。
- **代价**：跨模块内部契约需要 `pub(super)` 标注，diff 大且主要价值在
  可维护性而非行为；一次性移动会让 git blame 在文件边界处中断。
- **已知上限**：`admission.rs` 仍包含引擎循环与 `AppState`，不是纯类型
  模块；`server/tests.rs` 本身约 1k 行。若后续测试继续增长，可按主题再
  拆测试文件，而不需要再次移动生产代码。
- **重访条件**：如果 `admission` 与 `sse` 出现循环依赖、或内部类型被
  crate 其他模块误用，应重访更严格的 state/metrics 边界；如果服务层继续
  增长，应先控制职责而不是继续拆分碎文件。

## Verification

- `cargo fmt --all -- --check` 通过。
- `cargo clippy --locked --all-targets -- -D warnings` 通过。
- `cargo test --locked` 通过。
- `npm run verify-notes` 通过。
