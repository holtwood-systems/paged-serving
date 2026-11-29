# RTX 4090 argmax 修复后 DEV-13/14 serving 复测证据

- 状态：implemented（process）
- 日期：2026-11-29
- 关联：`2026-11-29-rtx4090-dev13-current-head-evidence.md`（修复前基线包）

## 决策

tiny-llm greedy argmax 两趟并行归约修复（`79aad62`）落地后，用同一测量契约复测
graph-scalar/graph-batch 两臂，验证 FFI harness 交替 A/B 收益（B=8 −3.5%、B=1 −7.9%）
在 serving 闭环中是否成立。

## 结果要点

- c8 graph-batch TPOT p50 3.76→3.63ms（−3.5%），与 FFI B=8 完全一致；c1 −6.5%，接近 FFI B=1 −7.9%。
- batch/scalar 吞吐比保持或略增：c2 1.44×、c4 1.64×、c8 1.93×。
- c8 graph-scalar 仅 −1.1%：scalar 高并发 TPOT 由逐行串行 decode 主导，argmax 占比稀释。
- 24/24 run 100% 成功，两臂 provenance audit valid。

## 过程教训（已发生的测量失败）

第二次矩阵首次启动即被 dirty 检查拒绝：前一结果包复制进仓库 results/ 后使
paged-serving worktree dirty，后续测量无法通过 clean provenance 门禁。
处置：远程结果包在传回本地并提交后即删除远程副本。这暴露了流程缺口——
远程同一仓库连续测量多个迭代版本时，results/ 落点与 dirty 门禁相互冲突，
未来可考虑测量机使用独立导出目录（本次未改脚本，仅记录）。

## 备选与放弃

- 复测全部四臂：放弃。c 手臂 graph 域才是 argmax 修复的相关对照，eager 两臂对本次
  问题无增量信息，减半测量时间。
- 跨包交错 A/B：放弃。两次测量相隔 2 小时的混淆风险由 FFI 交替 A/B 已独立证实
  同幅度收益部分缓解；serving 层交错需要双版本服务器编排，成本超出收益。
