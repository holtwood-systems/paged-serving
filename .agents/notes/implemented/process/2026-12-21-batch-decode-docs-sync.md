# Agent Note: batch decode 后的 serving 文档口径同步

Status: implemented

## Problem

paged-serving 的 README、BENCHMARKS 与 ROADMAP 仍停留在 batch decode
完成前的世界：它们把 tiny-llm 的 Transformer layer forward 描述为仍逐
序列执行，并把“融合 batch decode 后重采矩阵”列为计划中。事实上，
2026-11-29～12-01 已有多份 RTX 4090 closed-loop 证据：batch decode
四臂对照、permuted vec4 复测与 attention K-row vec8 配对验证。继续
保留旧口径会让控制面仓库低估当前后端能力，也会把不同代码代际的
吞吐平台混成一条叙事。

## Decision

用户可见文档改成三层准确口径：

1. 控制面 continuous batching 与数据面 decode 行批量前向是两件事；
2. tiny-llm 仅在策略 1、`logprobs_k == 0` 且通过校验的 decode-only 行数为
   {2,4,8} 的受限集合内合并层主体计算，其他行集合回落；
3. serving 数字按结果包和代码代际引用，既展示 batch/permuted/vec8
   证据，也保留 closed-loop、单模型、单硬件与 Poisson 未覆盖边界。

ROADMAP 不再把 decode 行批量前向列为未完成；通用 ragged prefill、
chunked prefill、prefix cache 和抢占仍保持冻结边界。

## Verification

- `git diff --check` 无输出。
- `npm run verify-notes` 通过：36 篇笔记的树结构、格式和相对链接均有效。

## Alternatives considered

- **只改 README** — 成本最低；但 BENCHMARKS 与 ROADMAP 是面试官追问
  数字和路线时的直接入口，单点修正会继续漂移，否决。
- **把 batch decode 写成完整 fused layer batch** — 叙事更强；但 prefill、
  logprobs、非目标行数仍有逐序列回落，且非默认 attention 模式会退化为逐行 attention，
  过度概括会在源码追问下失效，否决。
- **保留旧“逐序列”表述作为历史** — 历史结果包中保留是正确的；但 live
  README/ROADMAP 不是冻结快照，必须描述当前 HEAD，否决。

## Consequences

- **收益**：首页、结果索引和路线图不再互相矛盾；最强 serving 证据能
  被直接导航到，同时清楚区分控制面批调度和受限数据面批量计算。
- **代价**：TL;DR 表更长；后续新证据仍需要人工维护索引。本次不新增
  自动引用校验，也不重跑性能实验。
