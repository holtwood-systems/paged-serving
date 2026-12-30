# Agent Note: 按实际写入位置预留分页 KV

Status: implemented

## Problem

一个容量为 4 token 的空池在水位线为 1 时，无法启动长度为 4、只生成
1 token 的请求。长度为 3、生成 2 token 的请求也会停在 pending。
两者最后一次写入都在位置 3。原有计算把刚采样、尚未送入模型的 token
也算进了本步 KV。

## Decision

decode 写入位置是 `context_len - 1`，需要覆盖 `context_len` 个位置。
预留只计算下一次还需要 decode 的序列。单个 prompt 占满空池时允许
prefill 执行，若下步确实没有空间，走既有的逐序列分配失败路径。

同一位置约定也适用于 tiny-llm 的连续 KV。当前 context_len 等于容量时，
最后一个有效位置仍然可写。沿用[逐序列隔离](../feature/2026-11-09-abi-v3-per-seq-failure-capabilities.md)
的处理方式，只有超出容量的行被排除。先核对扁平数组的长度再分配序列，
非法 decode 行连同它在 Rust 批次中的 token 一起过滤，从而满足 ABI v3
不读取这些 token 的约定。

## Alternatives considered

- 按最大输出量提前预留能避免后续扩容失败，但会拒绝可在首步遇到 EOS
  或 stop 的请求，也改变了分页池按需分配的语义。
- 去掉增长预留能容纳更多 prefill，但整块对齐的并发请求可能一起扩容失败。

## Consequences

预留仍然只向前看一步。请求可以在填满最后一块时正常结束，若需要继续
写入则可能在下一步失败。零长度 prefill 会导致整个执行批次的形状校验失败，
引擎在分词后、准入前将零 token 输入作为空请求拒绝。

## Verification

`cargo test --locked --test integration_tests` 覆盖块长 1、2、4 的精确容量、
实际越界、首步 stop 后复用，以及 64 个整块 prompt 的并发增长预留。
`test_tokenizer_empty_prompt_does_not_poison_valid_batch` 使用本地 WordLevel
词表验证空白输入与正常输入隔离。测试使用 CPU，未运行分页 CUDA 推理。

在本地主机随机组合块长、池容量、调度预算、内存水位线、取消和提前 EOS。
1 万轮共 124919 个请求、139759 个调度步。每步检查块表覆盖范围和批内
块号唯一性，每轮确认全部请求只终止一次且最终 KV 占用为零。包含主动
制造的预算不足和超出水位线场景。

将这些约束固定在 `src/scheduler.rs` 的属性测试中。与早期临时实验分开，
新测试在每一步核对所有存活序列的物理块占用，包含本步没有排进批次的
序列。默认使用 proptest 常规用例数，扩大样本时可指定种子复跑。

```bash
PROPTEST_CASES=10000 PROPTEST_RNG_SEED=20261229 cargo test --locked --lib \
  scheduler::property_tests::prop_tight_kv_pool -- --exact
```

2026-12-30 使用上述种子在 CPU 上通过 10000 组输入。在隔离副本里仅将
decode 所需块数改回按 `context_len() + 1` 计算，同一测试失败并收缩至
一个请求。块长为 2，prompt 长度为 1，首次 decode 时实际输入长度为 2，
需要 1 个块，错误实现分配了 2 个。测试通过检查行块表长度检出多分配。

链接 tiny-llm 后，`cargo test --locked --features tiny-llm --lib tiny_llm_executor`
在主机侧验证连续 KV 容量刚好用满和超出一格时的行为，并覆盖
decode 长度错误与批次元数据不齐。真实后端及文本端到端用例还需要
GPU 和 `TINY_LLM_MODEL` 指向的 GGUF 权重。
