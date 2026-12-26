# Agent Note: loadgen KV 利用率采样器（/metrics 定时采样并入档）

Status: implemented

## Problem

`benchmarks/serving/methodology.md` 把 KV 利用率列为正式指标但标注「待实现」：
sweep 只有客户端侧延迟/吞吐数字，无法回答「内存压力门控何时介入、利用率
饱和点在哪里、高并发档是否真正压满 KV」这类服务端资源问题。ROADMAP 的
「补齐 KV 利用率采样」因此无法勾选。

## Decision

在 loadgen 内实现测量窗口同步采样器，而不是在 run_sweep.sh 外挂独立脚本：

- **opt-in 语义**：`--kv-metric-name <name>` 传入才启用（缺省不采样）。
  loadgen 是跨引擎工具，vLLM/llama-server 的 `/metrics` 没有
  `paged_engine_kv_utilization`；默认开启会让异引擎 run 产生「指标缺失」
  噪声，把「不适用」伪装成「采集失败」。传入 flag 即断言被测端暴露该指标，
  此时缺失本身就是值得计数的服务端回归。
- **窗口对齐**：采样任务随测量窗口启动（warmup 不计），随最后一请求
  完成停止；样本时间戳相对测量起点（ms），与 per_request 的
  `dispatch_offset_ms` 同基准，可直接对齐分析。
- **三类结果分别计数**：`samples`（成功解析）、`failed_polls`（传输层
  失败）、`missing_metric_polls`（200 响应但无此指标）。混为一谈会把
  「服务不可达」与「服务端未暴露指标」两种根因搅在一起。
- **原始序列落盘**：`<out去扩展名>.kv_series.jsonl`，每行
  `{"t_ms":..,"value":..}`；summary 内嵌统计（mean/max/p95/samples/
  failed/missing/series_path）。统计可以重算，原始序列不可再生的归档纪律
  与 per_request.jsonl 一致。
- **采样异常不致命**：采样器只观察不参与负载，任何失败都不使 run 失败，
  但计数必须进 summary——沉默的采样缺口比显式零样本更危险。

run_sweep.sh 在 `--engine paged-serving` 时自动传 `--kv-metric-name
paged_engine_kv_utilization`；其它引擎不传（语义不适用，非采集失败）。

## Alternatives considered

- **run_sweep.sh 外挂采样循环（shell 后台 curl）** — 实现更短；但采样
  窗口要靠 shell 与 loadgen 的输出文件猜测对齐，warmup/测量边界无法精确
  对应测量起点，且 Windows/容器环境的 shell 依赖更重。loadgen 本来就持有
  base_url、客户端与测量起点，内聚成本最低。
- **默认开启 + 自动探测指标名** — 对跨引擎矩阵更「智能」；但隐式行为
  会让历史 run 之间的口径漂移（某引擎版本改名即静默断采），违反方法论
  「口径不一致禁止引用」的纪律。显式 flag 的重复成本远低于口径漂移。
- **采样贯穿 warmup** — 能观察预热期内存爬升；但 warmup 长度任意、
  与测量结论无绑定关系，序列混窗反而需要额外标记位。需要预热期画像时
  可单独以 `--warmup-secs 0` 跑一轮全窗采样，不阻塞主路径。

## Consequences

- **收益**：KV 利用率从「待实现」变为有原始序列背书的一级指标；
  内存压力门控（http_429）与利用率时序可同窗分析；异引擎 run 不受
  噪声污染。
- **代价**：loadgen 增加一个后台任务与两个 CLI 参数；summary schema
  新增可选 `kv_utilization` 对象（schema v1 可选扩展，历史记录缺字段
  按未采集解释，与既有扩展规则一致）。
- **验证**：单元测试覆盖指标解析（含注释行/标签行/缺失）；axum 实测
  采样循环（值变化被逐 tick 记录、缺失与传输失败分别计数）；mock
  backend 服务端到端冒烟（summary.json 与 kv_series.jsonl 落盘一致）。
- **未覆盖**：取消/HOL/fairness 场景与真实 GPU 矩阵重采仍需 GPU 机器，
  本次只交付采样器与 CPU 可验证证据，ROADMAP 条目不勾选。
