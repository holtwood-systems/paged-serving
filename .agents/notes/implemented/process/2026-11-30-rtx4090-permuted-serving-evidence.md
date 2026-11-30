# Agent Note: RTX 4090 permuted vec4 serving 复测证据（DEV-13/14）

Status: implemented

## Problem

tiny-llm 两轮 w8a16 GEMM 优化（wo/w2 列内置换向量化 0212739 + 全量推广
2b9cb9e，FFI 交替 A/B 口径 B1 累计约 −22.5%、B4 −24%、B8 −8.3% step time）
只有固定 batch 静态证据；closed-loop serving 下收益保留多少需要复测——
batch 行数随到达节奏波动、prefill/decode 混合、非 {2,4,8} 行数回落逐行
路径的稀释效应都只在闭环中出现。

## Decision

用同一测量契约（四臂显式 env、env -i 受控启动、staging 防污染、逐臂
provenance）在 RTX 4090 复跑 closed c1/2/4/8 × work × 3 重复矩阵，结果
归档 `benchmarks/serving/results/2026-11-30-RTX4090-permuted-dev13`；对照
baseline 为 `2026-11-29-RTX4090-current-dev13`（8766e49，argmax 修复后、
permuted 前）。tiny-llm 37ccdd8、paged-serving 794d6cb。

核心结果：graph-batch 吞吐 c1 +18.3%、c2 +10.3%、c4 +16.1%、c8 +4.9%；
TPOT p50 c1 −20.9%、c2 −15.4%、c4 −26.7%、c8 −10.6%。graph-scalar 全并发
+14~17%（M=1 GEMV 同受益）。eager 域方向一致。48/48 run 100% 成功零错误。

## Alternatives considered

- 只做 FFI 静态证据外推：放弃，行数分布与 prefill 稀释只在闭环可见。
- 等 dp4a 等进一步优化后一次性复测：放弃，单变量归因原则——本轮变化
  仅为两轮 GEMM 优化，证据链更清晰。

## 结果与代价

- FFI 预测与闭环实测高度一致：c1 TPOT −20.9%（FFI B1 −22.5%）、
c4 −26.7%（FFI B4 −24%）、c8 −10.6%（FFI B8 −8.3%）——静态证据在闭环
保留，行数分布/prefill 稀释未显著侵蚀收益。c8 吞吐收窄 +4.9% 与 FFI B8
收益最小一致（瓶颈转向 attention 与 ALU-bound 残部）。证据包入库，
report.md 严格限定结论边界。
- 代价：四臂 × 12 单元格测量约 70 分钟远程 GPU 时间。

## Risks

- 对照 baseline 与本轮相隔一天，GPU 时钟/温度状态不可控因素存在；
  两臂同机同模型同数据集，趋势方向可信度高于绝对幅度。
