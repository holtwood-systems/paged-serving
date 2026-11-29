# Agent Note: RTX 4090 argmax 修复后 DEV-13/14 serving 复测证据

Status: implemented

## Problem

tiny-llm greedy argmax 两趟并行归约修复（79aad62）的 FFI 交替 A/B 收益
（B=8 −3.5%、B=1 −7.9%）需要在 serving 闭环中验证是否成立、幅度保留多少。

## Decision

用同一测量契约复测 graph-scalar/graph-batch 两臂（closed c1/2/4/8 × work × 3 重复），
归档 `benchmarks/serving/results/2026-11-29-RTX4090-argmax-fix-dev13`，与修复前包
逐单元格对照。

核心结果：c8 graph-batch TPOT p50 3.76→3.63ms（−3.5%）与 FFI B=8 完全一致；
c1 −6.5% 接近 FFI B=1 −7.9%；batch/scalar 吞吐比保持或略增（c2 1.44×、c4 1.64×、
c8 1.93×）；c8 graph-scalar 仅 −1.1%（scalar 高并发 TPOT 由逐行串行 decode 主导，
argmax 占比稀释）；24/24 run 100% 成功，两臂 provenance audit valid。

## Alternatives considered

- 复测全部四臂：放弃，eager 两臂对 argmax 修复验证无增量信息，减半测量时间。
- 跨包交错 A/B：放弃，2 小时间隔的混淆风险由 FFI 交替 A/B 独立证实同幅度收益
  部分缓解；serving 层双版本交错编排成本超出收益。

## 结果与代价

- FFI harness 预测在 serving 闭环成立且幅度吻合，证据链闭环。
- 代价：跨包对照相隔约 2 小时未交错，残余混淆风险已在报告边界披露。
