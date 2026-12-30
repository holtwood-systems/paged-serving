# Paged-Serving 路线图

> **当前定位**：Serving 控制面的**架构练习作品**。v0.2.0 控制面核心已经稳定，
> 仓库保持 `active`，只继续完善可信评测、跨引擎验证与上游贡献；功能边界冻结。
> 计算后端双路径：默认 CPU 参考执行器（CI/确定性）；`tiny-llm` feature 下接入
> 真实 CUDA 后端，**分页 KV 策略 1（block_tables）默认启用**。本仓库的价值在
> 调度器、分页 KV 内存管理与资源不变量，不在计算 kernel。

## 近期实施清单（2026-12-30）

先复测输入行、KV 和流式交付，再确认真实负载走了哪些计算路径。下表按
依赖排序。勾选只表示该项已有可复跑的实现，历史包保留原测试版本。

| 顺序 | 在哪里做 | 工作与验收 |
|---|---|---|
| [x] S0 小池回归 | `src/scheduler.rs` 中的 `prop_tight_kv_pool` | 混合长度、取消、提前 EOS、内存水位线和 token 预算。逐步检查实际输入量与所有存活序列的块号，每个序列只终止一次，最后全部块可用 |
| [x] S0 流式差分 | `tests/server_integration.rs` 中的 `test_byte_fallback_stream_matches_unary` | 用[小词表](tests/fixtures/byte_fallback.json)拆分中文和 emoji，比较两个候选的 SSE 和非流式输出。覆盖相互包含的 stop、命中长度上限及 EOS。队列容量 1 时核对文本、logprobs、字节偏移、usage 和唯一终态。慢消费者继续单独测试 |
| [x] S1 编号隔离用例 | `tests/tiny_llm_backend.rs` 的 `tiny_llm_backend_colliding_ids_keep_independent_kv` | 让 7 和 4294967303 分别存活，释放另一行并复用其空位，逐 token 对照单独执行。两种 KV 的 CPU 模拟通过。故意破坏存活行状态时均能检出 |
| [ ] S1 真实回归 | `tests/tiny_llm_backend.rs`、`tests/tiny_llm_text_e2e.rs` 和 `tests/tokenizer_real_diff.rs` | 按[接入说明](README.md#接入-tiny-llm)分别设置策略 1 和 2，串行执行三个测试目标。每种策略应实际运行 5 个后端用例、3 个文本用例、1 个分词器用例。编号隔离也必须在真实设备复测 |
| [ ] S2 分派诊断 | `src/tiny_llm_executor.rs`、相邻仓 `tiny-llm/src/ffi.cpp` | 采集送入 ABI 的行数、合格 decode 行数、实际批量行数与回退原因。按同一个 step 对账，保留部分失败行前后的映射，诊断关闭时无额外同步或逐步日志 |
| [x] S3 离线审计 | `benchmarks/serving/dev13_summary.py` 和 `audit_dev13_pair.py` | 81 项离线测试通过。合成负载验证正反两轮、重复编号、缺测和身份冲突，见[汇总与配对记录](.agents/notes/implemented/bug-fix/2026-12-30-dev13-summary-repeats.md) |
| [ ] S3 性能复测 | `benchmarks/serving/dev13_ab.sh` | 固定二进制、数据、模型和 graph 设置，完成下面两种运行顺序。缺独立环境、功能失败或来源不明时停在 S1/S2 |

### S0 复跑

```bash
set -e
PROPTEST_CASES=10000 PROPTEST_RNG_SEED=20261229 cargo test --locked --lib \
  scheduler::property_tests::prop_tight_kv_pool -- --exact
cargo test --locked --test integration_tests test_kv_boundary_uses_only_consumed_tokens
cargo test --locked --test server_integration
python3 -m unittest discover -s benchmarks/serving -p 'test_*.py'
```

精确过滤的测试应显示 1 项通过。若发现失败，先保存收缩样本与第一个错误步，
再补固定用例。默认 CPU 套件不包含需要 GGUF 的真实后端验证。

若有匹配的 Qwen2.5-0.5B-Instruct `tokenizer.json`，可在 CPU 上单独运行
默认忽略的真实分词器测试。下例使用并排检出的 `tiny-llm`。本轮将文件
SHA-256 与 2026-11-29 graph-batch 结果中的分词器哈希核对后，30 条编码
样例、词表大小和特殊 token 均通过。这里无需加载 GGUF。

```bash
set -e
: "${PSERV_TOKENIZER_JSON:?}"
export PSERV_TOKENIZER_JSON
export PSERV_TOKENIZER_FIXTURE="$PWD/../tiny-llm/tests/data/tokenizer_fixture.json"
cargo test --locked --test tokenizer_real_diff -- --ignored
```

### S1 无卡构建与真实复测的分界

本轮已用 CUDA 12.8、sm_86 构建相邻仓的 `libtiny_llm.a`。Debug 和 Release
服务程序均包含 5 个 C ABI 函数并解析到 `libcudart.so.12`。启用 `tiny-llm`
后 193 项库测试及 1 项分词器差分通过，另 5 项后端测试与 3 项真实文本测试
只确认已链接并注册。以下命令可在已安装工具链但无设备时核对构建。把架构
参数改为目标机器的值，保留独立构建目录。真实运行按 [README](README.md#接入-tiny-llm)
中的配置，分别测试两种 KV 策略。

```bash
set -e
: "${CUDA_HOME:?}"
TINY_LLM_DIR="$(mktemp -d)"
export CUDA_HOME TINY_LLM_DIR
printf 'Native build %s\n' "$TINY_LLM_DIR"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S ../tiny-llm -B "$TINY_LLM_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTS=ON
cmake --build "$TINY_LLM_DIR" --target tiny_llm tiny_llm_tests --parallel 4
cargo test --locked --features tiny-llm --no-run
cargo test --locked --features tiny-llm --lib
cargo test --locked --features tiny-llm --test tiny_llm_backend --test tiny_llm_text_e2e \
  --test tokenizer_real_diff -- --include-ignored --list
cargo build --locked --release --features tiny-llm --bin paged-serving
```

### S3 复测和停止条件

仅在 S1 通过、S2 能确认路径后运行。先检查设备使用授权、端口和测试进程
归属。驱动会启动和结束自己的本地服务。准备同源 Release 静态库、匹配的
GGUF 与 tokenizer、两个干净仓库和 matplotlib。以下变量均传绝对路径，
`RESULTS_PARENT` 选在两个仓库之外。两个子目录必须尚不存在。
脚本保留调用方的 CUDA 设备限制，多卡时需能按服务 PID 查到唯一 GPU UUID。
若 PID 命名空间无法对齐，保留 staging 日志，换到可独立核对的环境再跑。

```bash
set -e
: "${TINY_LLM_DIR:?}" "${TINY_LLM_MODEL:?}" "${PSERV_TOKENIZER_JSON:?}" "${RESULTS_PARENT:?}"
export TINY_LLM_DIR
unset TLLM_FFI_DEBUG ALLOW_DIRTY
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --features tiny-llm --bin paged-serving
cargo build --locked --release --bin loadgen
mkdir -p "$RESULTS_PARENT"
manifest="$(mktemp "$RESULTS_PARENT/inputs.XXXXXXXX")"
sha256sum target/release/paged-serving target/release/loadgen "$TINY_LLM_DIR/libtiny_llm.a" \
  benchmarks/serving/datasets/synth/work.jsonl "$TINY_LLM_MODEL" "$PSERV_TOKENIZER_JSON" > "$manifest"
for order in ab ba; do
  arms="graph-scalar graph-batch"
  if [ "$order" = ba ]; then arms="graph-batch graph-scalar"; fi
  out="$RESULTS_PARENT/$order"
  ARMS="$arms" bash benchmarks/serving/dev13_ab.sh "$TINY_LLM_MODEL" "$PSERV_TOKENIZER_JSON" "$out"
  sha256sum --check "$manifest"
  for arm in graph-scalar graph-batch; do
    python3 benchmarks/serving/validate_results.py "$out/$arm"
    python3 benchmarks/serving/audit_provenance.py --expect-valid --check-files "$out/$arm"
  done
  python3 benchmarks/serving/dev13_summary.py "$out"
done
```

驱动会生成每臂的图表和 `summary_table.csv`。检查结果后按
[报告模板](benchmarks/serving/RESULT_REPORT_TEMPLATE.md) 在每个臂目录写
独立的 `report.md`，列出失败、跳过和未收敛点。两臂总报告无法替代单臂
报告。完成四份报告后再执行正式检查。

```bash
set -e
: "${RESULTS_PARENT:?}"
for order in ab ba; do
  for arm in graph-scalar graph-batch; do
    python3 benchmarks/serving/validate_results.py --formal "$RESULTS_PARENT/$order/$arm"
  done
done
python3 benchmarks/serving/audit_dev13_pair.py "$RESULTS_PARENT/ab" "$RESULTS_PARENT/ba"
```

每个方向各 2 臂 × 4 档并发 × 3 次重复，两轮合计 48 个 run。
配对程序只读核对四个目录中的 GPU UUID、开关、启动顺序、版本和输入哈希。
文件内容由上面的清单和单臂 `--check-files` 另行复算。结构或来源矛盾返回 1。
退出码为 0 时继续看 JSON，`hold` 要先处理 `limitations`，`comparable`
表示允许比较，也可能是负向变化。

每档分别报告吞吐、TTFT p95、TPOT p50、成功率和 429。
分组重复极差除以均值超过 10%、出现错误或
拒绝时，保留负结果并停止归因。c1 无批量行，差异超出噪声时先复测同配置
A/A。两种顺序结论相反时不给收益结论。只有在回退确实占用主要时间时，
才评估非标准行数分组。单独开启诊断的运行不参与正式配对。

## 已完成（v0.1.0）

- [x] PagedAttention 风格 BlockPool + PageTable
- [x] Continuous batching 调度（prefill/decode 动态混合）
- [x] 内存压力感知与 OOM 防护
- [x] OpenAI 兼容服务（/v1/completions、/v1/chat/completions、SSE）
- [x] 资源不变量属性测试（used + free == total 等）

## P0 正确性修复（已完成）

- [x] T0：fmt / clippy 恢复 CI 绿色
- [x] T1：执行输出契约校验（坏后端不得卡死请求）
- [x] T2：调度器内存水位线 + decode 增长预留
- [x] T3：修复 pending 队头阻塞（HOL）
- [x] T4：后端序列生命周期钩子 + tiny-llm KV 释放
- [x] T5：超时重试声明幂等性
- [x] T6：浮点参数 NaN 校验
- [x] T7：Unicode stop 序列字节偏移修复
- [x] T8：文档与代码事实对齐

## P1（已完成）

- [x] T9：Chat Completions 应用真实 chat template（Qwen2 `<|im_start|>`，HF tokenizer）
- [x] T10：引擎指标 /metrics + CB on/off benchmark
- [x] T11：tiny-llm 策略 1（分页 KV C ABI，跨仓库）——ABI v2 + 真实块表，默认策略 1；llama.cpp 逐 token 对齐 + 3 并发 e2e 通过（2026-08-18）
- [x] T12：安全 HF 增量解码——升级 tokenizers 到 0.21，使用官方逐步流式 decode
  处理 BPE/WordPiece/byte-fallback 边界；中间片段与最终一次性 decode 等价。
- [x] 首份真实 CUDA serving 结果——closed-loop 1/2/4/8 与 Poisson 0.5x/1.0x/2.0x
  均已归档（RTX 3060 Laptop 6GB、模型 SHA-256、双仓 clean commit、21 个 run）；
  吞吐平台与 429 拐点作为后续 batch 执行优化的基线，而非泛化性能主张。

## P2：流式可观测性与可复现实验（进行中）

- [x] HuggingFace 安全增量流式——真实 CUDA HTTP
  [canary](benchmarks/serving/results/2026-09-04-RTX3060Laptop-paged-serving-p2-stream-canary/)
  已归档 16 个可见文本片段和 15 个分片间隔样本；它是功能验证，不替代完整矩阵。
- [x] Poisson 到达可复现——`loadgen --seed` 写入 `summary.json`；`run_sweep.sh` 默认
  `20260904 + repeat - 1`，同时写入逐 run 元数据。
- [x] 以 P2 代码重新采集正式 closed-loop / Poisson
  [矩阵](benchmarks/serving/results/2026-09-04-RTX3060Laptop-paged-serving-p2-streaming/)：
  21 个 run 已归档当前流式 TTFT、TPOT、inter-chunk 与固定 seed；closed c1/c2/c4 和
  全部 Poisson 的 TTFT p95 未通过 10% 收敛门槛，结论仅作边界证据。
- [x] tiny-llm 正常 greedy 的批量末端后处理——`logprobs_k == 0` 时每序列 layer forward
  后把末层 hidden 写入 GPU batch buffer；`tinyllm_step` 末尾批量执行 final RMSNorm、LM
  head 与 argmax，并一次回传整批 token。真实模型 device/host 对照、策略 1/2 差分与本仓
  三并发 feature e2e 已复验；这仍不是性能报告。
- [x] 上述干净提交的真实 CUDA HTTP [功能 canary](benchmarks/serving/results/2026-09-05-RTX3060Laptop-paged-serving-p2-batch-postprocess-canary/)——closed c=4 的 4 个 smoke
  请求成功，原始请求、模型 SHA-256 与双仓 commit 已归档；`n=1`、无预热，不能用作性能结论。
- [x] 批量末端后处理后的真实 CUDA HTTP [正式矩阵](benchmarks/serving/results/2026-09-07-RTX3060Laptop-paged-serving-p2-batch-postprocess-streaming/)——21 个 run 绑定双仓 clean commit、
  模型 SHA-256、固定 Poisson seed 与逐请求记录；closed-loop 全部成功，Poisson 0.64 / 1.28
  req/s 分别有 9 / 74 个 429。c1/c4 通过 TTFT p95 与吞吐的 10% 重复波动检查，c2/c8 与
  Poisson 的未收敛结果保留在报告中；没有跨版本速度归因。
- [x] tiny-llm decode 行批量前向与 serving 复采——策略 1、`logprobs_k == 0`
  且通过校验的 decode-only 行数为 {2,4,8} 时，层主体投影按 batch 合并；当前 FFI
  固定行 stride 视图下 K/V scatter 与默认 direct+split-KV attention 也按行合并，
  graph 开启时按 B 分桶；RTX 4090 closed-loop 四臂对照中 graph-batch/graph-scalar
  吞吐 c2 +40.2%、c4 +63.5%、c8 +88.3%。这不是通用 ragged prefill；prefill、
  logprobs、策略 2 调用或其他行数仍逐序列，非默认 attention 模式只使 attention 逐行执行。
  2026-12-30 离线复核四臂共 48 个 run 的数据与来源结构均通过；四臂均缺独立
  `report.md`，单臂 `--formal` 均失败，两个 graph 臂 c2 的 TTFT p95 未收敛，
  此次未重算原模型或 tokenizer 哈希。当前修复按 S1 至 S3 重新验证。

## 阶段 1：巩固（低成本，面试前做一次）

- [x] README 补一节「调度器设计讲解」：状态机、准入控制、抢占策略（面试讲述用）
- [x] 属性测试补充：请求取消/失败后的资源归还穷举场景

## 阶段 2：真实后端对接（已完成）

**与 tiny-llm 对接，形成控制面 + Runtime 的完整验证链**
- [x] 定义 EngineBackend trait，把 tiny-llm 作为真实执行后端接入
      （`GPUExecutorTrait` + `TinyLlmExecutor` 适配器，C ABI 经 `tiny_llm_ffi`）
- [x] 真实模型的端到端 serving：分页 KV + 连续批处理 + 真实 token 生成
      - 引擎驱动 + 真实后端已验证（`cargo test --features tiny-llm`，
        3 并发请求、KV 生命周期、资源守恒、能力声明）
      - tokenizer 词表对齐：`--tokenizer <tokenizer.json>` 启用 HF tokenizer
        （真实 BOS/EOS/PAD 探测），差分测试与 tiny-llm 权威 fixture 逐 id 对齐
        （`tests/tokenizer_real_diff.rs`、`tests/tiny_llm_text_e2e.rs`）
      - **分页 KV 策略 1 默认启用**（真实 `block_tables`）；
        `PAGED_SERVING_TINY_LLM_STRATEGY=2` 可回退连续 KV。请求 1 与 llama.cpp
        greedy 全序列对齐；请求 2 因 W8A16 vs Q4_K_M 量化分歧，断言为
        前缀一致 + EOS（见 `tiny_llm_text_e2e.rs`）
- [x] 并发压测：资源守恒、尾延迟、失败传播
      （Mock/CPU 后端先行，真实 tiny-llm 后端接入后直接切换 executor 复用场景：
      `tests/concurrency_stress.rs` 断言 + `benches/concurrency_benchmark.rs` 性能基线）

## 阶段 3：可信评测与上游贡献（当前）

- [x] closed-loop / Poisson 两种负载使用统一的请求起点、全局墙钟与 token coverage
- [x] 2026-11-05：RTX 4090 closed-loop 收敛矩阵两份——独占 GPU 包 c1–c8
      12/12 run 通过 10% 收敛门（吞吐 284.8→302.3 tok/s、TPOT 2.63→20.38 ms），
      共享环境包互为对照（外部租户占卡使 c8 TPOT 放大约 3 倍），环境归因数据闭环
      （[独占包](benchmarks/serving/results/2026-11-05-RTX4090-exclusive-gpu/report.md)、
      [共享包](benchmarks/serving/results/2026-11-05-NVIDIA-GeForce-RTX-4090/)）
- [x] 2026-11-06：客户端侧故障注入 5/5 断言全绿（SSE 中途 RST、慢消费者、flood
      准入、非流式断连、泊松混合流量）；E3 抓出调度器容量未与后端联动的准入缺陷
      并同批修复（[`tests/evidence/2026-11-06-fault-injection/`](tests/evidence/2026-11-06-fault-injection/README.md)）
- [x] 2026-11-06：Qwen2.5-7B serving canary 采集并完成审计——整包标记
      **invalid / unverified**（c1 TPOT 与 tiny-llm 同模型 bench 矛盾、低于
      权重读取带宽理论下限、缺 provenance 与模型身份证据）；包内
      78 tok→5 blocks 与 TTFT/TPOT/吞吐观测均不作数。审计目录与重跑条件保留
      ([AUDIT.md](tests/evidence/2026-11-06-7b-serving/AUDIT.md))
- [x] 2026-11-29～12-01：batch decode 后续证据链完成闭环——四臂对照、
      permuted vec4 复测和 attention K-row vec8 配对验证均归档；最新结论限定于
      RTX 4090、Qwen2.5-0.5B、closed-loop work 数据集，未覆盖 Poisson 到达或生产 SLO
      （[四臂](benchmarks/serving/results/2026-11-29-RTX4090-current-dev13/report.md)、
      [permuted](benchmarks/serving/results/2026-11-30-RTX4090-permuted-dev13/report.md)、
      [vec8](benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/report.md)）
- [ ] paged-serving / llama-server / vLLM 三后端结果绑定 commit、模型与量化口径
- [ ] 7B 单流 TPOT 异常定位（per-step kernel 计时 / FFI step 探针），再决定是否重采矩阵
- [ ] `/readyz` 在权重后台加载期间即返回 200 的预热期竞态（7B 包记录：加载完成才
      ready 或预热期 503）；复核时核对进程、端口、加载日志和首次 HTTP 应答，
      只有同一进程在加载完成前返回 200 才设计加载状态机
- [ ] 取消/HOL/fairness 场景矩阵，原始请求与负结果一并归档（KV 利用率采样器已落地：loadgen `--kv-metric-name` 测量窗口采样 + 原始时序入档，见 2026-12-26 笔记；真实矩阵重采仍待 GPU）
- [ ] 把本仓库的调度练习转化为对 vLLM / SGLang 的理解与 PR
- [ ] 从调度器/内存管理相关的 good-first-issue 入手

## 明确不做（冻结边界）

- 不实现抢占（vLLM 式 swap / preempt-resume）
- 不实现 chunked prefill
- 不实现 prefix caching
- 不实现生产级 CUDA kernel（真实 kernel 在 tiny-llm 仓库）
- 不声称生产级 serving 能力；只有方法论、原始数据与边界完整时才发布学习评测数字
- 不重复实现 vLLM 已有的完整功能栈

跨仓工作指向：

- tiny-llm 负责分页 decode 取址、批量分派及 CUDA Graph 重放，控制面负责请求级对账；
  在现有受限 decode batch 之外评估更长上下文、动态行数和 profiler 分解；direct paged decode、split-KV 与分页 CUDA Graphs 已是当前实现，不再作为候选重写
- 上游：把调度练习转化为 vLLM / SGLang 小 PR（选项 B）
