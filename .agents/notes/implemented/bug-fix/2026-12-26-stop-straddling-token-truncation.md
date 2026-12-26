# Agent Note: stop 序列落入单 token 内部时截断错误导致 stop 文本泄漏

Status: implemented

## Problem

`tokens_before_char`（`src/engine.rs`）把输出 token 截断到 stop 序列起点之前，
文档承诺「stop 序列开头的部分 token 也会一并移除，保证输出中绝不残留
stop 序列」。实现只在某 token **起始**字节已超过 stop 起点时才停止保留；
当 stop 起点落在某 token 解码文本**内部**（len + piece_len > byte_offset）时，
该跨界 token 被完整保留——stop 序列本身随之进入最终输出文本。

SimpleTokenizer 逐字符解码永远不会跨界，因此全部既有测试（单字符 token）
无法暴露该缺陷；真实 BPE tokenizer 的多字符 token 是常态，`stop="\n\n"`、
`"User:"` 等极易跨界。用逐 token 滞后解码器探针复现：pieces
`"ab"/"cd"/"ef"/"gh"`、`stop="d"`（落在 piece `"cd"` 内部，offset 3），
非流式响应文本为 `"abcd"`——完整包含 stop 序列。

## Decision

`tokens_before_char` 增加跨界判定：累加某 token 字节长度后若
`len > byte_offset`，该 token 跨越 stop 起点，整枚不予保留（返回其下标）。
边界语义不变：stop 起点恰好落在 token 边界时，该 token 仍被排除
（`len >= byte_offset` 先命中）；token 完整位于 stop 之前时保留。

这是 token 粒度的保守截断：跨界 token 中位于 stop 之前的合法文本也一并
舍弃。token 不可分割（KV/位置状态以 token 为单位），无法保留半枚 token，
此为设计固有取舍而非实现缺陷。

同步沉淀两条流式一致性回归（探针转化）：

1. 对齐场景（stop 与 piece 边界对齐）：流式拼接 == 非流式文本，两者均不含
   stop 序列；
2. 跨界场景：非流式与流式都不含 stop 序列。

## Alternatives considered

- **文本级（字符级）精确截断** — 能保住跨界 token 内 stop 之前的文本；
  但输出 token 序列是 KV 释放、usage 计费与 logprobs 对齐的唯一事实源，
  半枚 token 无法在 token 序列中表示，会引发更深的一致性问题，否决。
- **维持现状并在文档中降级承诺** — 缺陷在真实 BPE 下高频可触发
  （多字符 token 是常态），且修复只需一个条件分支，否决。

## Consequences

- **收益**：非流式响应不再可能包含 stop 序列本身；跨界场景下流式拼接与
  非流式文本恢复一致（探针 2 实证）。OpenAI 兼容语义达标。
- **代价**：跨界 token 内 stop 之前的合法文本被一并舍弃（固有取舍，已
  在函数文档中载明）。
- **已知边界（不属于本修复范围）**：stop 序列跨越多步生成时，其前几个
  字节可能已在命中前作为片段流出（流式不可撤回，业界通行行为）；完整
  stop 序列在任何解码器滞后对称性下都不会流出——扫描解码器与输出
  解码器同步喂入且扫描先行，命中步的输出推送被抑制。

## Verification

- 新增 `probe_stop_inside_piece_unary_excludes_stop`：修复前
  `unary == "abcd"`（含 stop `"d"`）失败，修复后 unary/streamed 均为
  `"ab"` 通过；
- 既有 stop 测试矩阵（普通命中、max_tokens 边界、Unicode、未命中、
  流式对齐）全部保持通过。
