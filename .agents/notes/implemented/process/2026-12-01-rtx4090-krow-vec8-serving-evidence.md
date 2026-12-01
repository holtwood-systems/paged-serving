# Agent Note: RTX 4090 attention K-row vec8 serving 配对证据

Status: implemented

## Problem

tiny-llm `eea295c` 把 decode attention QK 的 K 行读取改成 16B 向量加载。
kernel/FFI 证据为正，但第一轮四臂 serving 只拿到 vec8 单臂机制矩阵；
与前一天 permuted 结果对比不能排除 GPU 状态、构建差异和运行顺序，
不能直接作为因果结论。c8 closed-loop 还在历史测量中表现出较大 repeat
离散，必须把 decode 主指标与吞吐/排队噪声分开。

## Decision

用同一 paged-serving commit `d47e14d`、同一模型/tokenizer、同一 graph-batch
测量契约，在 RTX 4090 上分别链接 tiny-llm base `b16ccfd` 与 vec8
`eea295c` 的两份独立 release binary，顺序跑 closed c1/2/4/8 × work × 3
重复。binary sha256、环境变量、provenance 与原始 per-request 结果归档在
`benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/`。

解释结果时把 TPOT p50 作为 decode kernel 的主指标，把 output throughput
作为闭环辅助指标；c8 throughput 若与 TTFT/排队波动同向，不直接归因于
decode kernel。该选择的原因是 vec8 不改变 prefill、调度、HTTP 或采样语义，
而 closed-loop throughput 包含这些非实验变量。

## Alternatives considered

- 只做第一轮 vec8 四臂并与旧 permuted 结果跨日比较：放弃；跨日 GPU 状态
  不可控，且不能把 base/vec8 作为唯一变量隔离。
- 给 kernel 加运行时开关后同一 binary A/B：放弃；额外 dispatch 面本身会
  改变被测对象，双独立 binary 的 provenance 更清楚。
- 把 c8 throughput 直接写成回归：放弃；该臂 TPOT 仍改善，而 TTFT 反向且
  不属于被优化路径，直接归因会混淆排队噪声与 decode kernel 因果。

## Consequences

配对结果：TPOT p50 c1 −1.73%、c2 −2.57%、c4 −2.89%、c8 −2.52%；
output throughput c1 +1.25%、c2 +1.38%、c4 +1.30%，c8 −2.88%但伴随
TTFT 反向波动，标记为未分辨/噪声支配。24/24 run 全部成功零错误。
结论是 serving 级小幅正收益成立，幅度远小于孤立 attention kernel，
不能写成大幅端到端加速。vec8 → base → vec8 的测量顺序还形成前后夹逼：
两次 vec8 TPOT 中位数最大偏差约 0.4%，而 base TPOT 一致更慢，增强了
因果解释；同一 bracket 下 c8 throughput 两次 vec8 离散约 3.3%，支持把
该指标标记为噪声支配。

代价是两轮 graph-batch 矩阵约 20 分钟远程 GPU 时间；测量仍是顺序整臂
而非逐 repeat 交织。c8 throughput 若要更强结论，需要更多交替重复或
decode 稳态窗口计量。
