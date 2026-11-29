# Agent Note: RTX 4090 当前 HEAD DEV-13/14 serving A/B 证据

Status: implemented

## Problem

既有 DEV-13/14 serving 证据只在 RTX 5070 Ti 且基于旧 tiny-llm commit，不能外推到
当前 master（cb92453）或 RTX 4090；FFI harness 的 3.789× 步延比只是固定 B=8 静态
证据，需要 closed-loop serving 闭环验证批量收益保留多少。

## Decision

用修正后的测量契约（四臂显式 env、env -i 受控启动、staging 防污染、逐臂 provenance）
在 RTX 4090 跑 closed c1/2/4/8 × work × 3 重复四臂矩阵，结果归档
`benchmarks/serving/results/2026-11-29-RTX4090-current-dev13`。

核心结果：graph-batch/graph-scalar 吞吐 c2 1.402×、c4 1.635×、c8 1.883×，c1 持平；
c8 graph-batch TPOT p50 较 scalar −70.6%；eager 域对照显示 c8 处 graph-batch ≈
eager-batch，批量 kernel 变大后 CUDA graph launch 收益被稀释；48/48 run 100% 成功。

过程教训：测量机复用同一仓库时，结果包复制进仓库 results/ 会使 worktree dirty，
阻断后续测量的 clean provenance 门禁；远程副本传回本地提交后即删除。

## Alternatives considered

- 复用 RTX 5070 Ti 旧证据做趋势外推：放弃，跨 GPU/跨 commit 无推断效力。
- 只跑 graph 两臂：本次保留四臂，eager 两臂为 graph 收益归因提供对照基线。

## 结果与代价

- 证据包 226 文件入库，report.md 严格限定结论边界，不外推生产 SLO/跨 GPU。
- 代价：四臂 × 12 单元格测量约 70 分钟远程 GPU 时间。
