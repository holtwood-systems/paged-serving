# Agent Note: reqwest 移出默认构建——loadgen feature-gate

Status: implemented

## Problem

跨仓对抗性审查（2026-12-20）按依赖闭包分析确认：`reqwest` 是
`src/bin/loadgen.rs` 压测客户端与集成测试的 HTTP 客户端，与 serving 核心
（engine/scheduler/server）无关，但作为无条件 `[dependencies]` 进入默认构建，
其传递闭包约 51-66 个包全部由默认构建承担。库定位的仓不应让压测工具依赖
污染核心构建面。

## Decision

`reqwest` 改为 optional 依赖，由新增 `loadgen` feature 启用：

1. `[dependencies]` 中 reqwest 加 `optional = true`；新增 feature
   `loadgen = ["dep:reqwest"]`；
2. `src/bin/loadgen.rs` 登记为显式 `[[bin]]` 并设 `required-features = ["loadgen"]`——
   默认 `cargo build` 不再构建 loadgen，`cargo build --features loadgen`（或
   `--all-features`）启用；
3. 集成测试（`tests/server_tcp_lifecycle.rs`）需要 reqwest 作为 HTTP 客户端，
   在 `[dev-dependencies]` 中保留同版本非 optional 条目——仅测试构建可见，
   不进入发布/默认 lib/bin 构建；
4. `tests/loadgen_cli.rs` 登记为显式 `[[test]]` 并设
   `required-features = ["loadgen"]`：它用 `env!("CARGO_BIN_EXE_loadgen")`
   执行真实 loadgen 子进程，而 optional bin 在默认构建中不存在；默认
   `cargo test` 跳过该目标，不能让它编译成功后只在运行时因文件缺失失败；
5. CI 在默认 `cargo test` 之外显式执行
   `cargo test --locked --features loadgen --bin loadgen` 与
   `cargo test --locked --features loadgen --test loadgen_cli`，保留 loadgen
   单元测试与真实 CLI 子进程回归；clippy 的 `--all-targets` 也启用
   `loadgen`，避免 optional bin/test 静默退出 lint 覆盖。benchmark 脚本与
   当前文档的 loadgen 构建命令同步带 `--features loadgen`。

## Alternatives considered

- **loadgen 拆为独立 workspace bin crate**——隔离更彻底，但引入 workspace
  结构与第二个 crate 的维护面，对一个学习仓的压测小工具而言过重，否决；
  若未来 loadgen 继续长大（更多场景/报表），可重访。
- **测试客户端改用裸 hyper/axum 重写**——消除 dev-dependency 副本，但
  测试代码重写量大且无行为收益，dev-dependency 不影响发布构建，否决。
- **维持原状**——serving 默认构建持续背负 60 余个无关包，否决。

## Consequences

- **收益**：默认 `cargo build`/`cargo check` 依赖树从 223 减至 157 个唯一包
  （-66）；serving 核心的编译时间与供应链面同步收缩；reqwest 及其 rustls/hyper
  闭包的版本升级噪音只在启用 loadgen 时出现。
- **代价与已知上限**：`cargo build` 默认不再产出 loadgen——习惯直接运行
  `cargo run --bin loadgen` 的调用者需要加 `--features loadgen`；默认
  `cargo test` 也不覆盖 loadgen bin/CLI，覆盖由 CI 的 feature-enabled
  目标命令或本地同一命令承担；dev-dependencies 中 reqwest 出现第二份条目
  （cargo 解析为同一版本，无重复编译，但两处版本约束需手工保持同步）。
  重访条件：loadgen 功能扩展或 reqwest 版本分叉维护成本出现时，应拆独立
  crate。

## Verification

- `cargo check`（默认）通过；`cargo tree -e normal` 中 reqwest 缺席，
  唯一包 157；`--features loadgen` 时为 223；
- `cargo check --features loadgen` 通过（loadgen bin 编译）；
- `cargo check --tests` 通过（集成测试经 dev-dependencies 获得 reqwest）；
- 2026-12-20 补充：首次 gate 漏掉了 `tests/loadgen_cli.rs` 的 optional-bin
  运行契约，导致 msrv 默认 `cargo test` 在 CI 中编译该测试后找不到
  `target/debug/loadgen`（6/6 失败）；补充显式 test target 与 CI
  feature-enabled 命令后，默认 `cargo test` 的目标清单不再包含
  `loadgen_cli`，`cargo test --locked --features loadgen --test loadgen_cli`
  6/6 通过。
