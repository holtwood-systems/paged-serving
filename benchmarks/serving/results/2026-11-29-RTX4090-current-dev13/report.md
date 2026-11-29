# DEV-13/14 批量 decode 端到端 A/B — RTX 4090 当前 HEAD 复测

## 范围与结论

- 日期 / 硬件：2026-11-29（UTC）；NVIDIA GeForce RTX 4090 24GB（sm_89），
  driver 570.86.10，CUDA 12.8.61；发压与被测同机（127.0.0.1:3111），
  测量期间 GPU 无其他计算进程。
- 被测 commit：paged-serving `72f6c40`；tiny-llm `cb92453`（当前 master
  HEAD，含批量 scatter、批量 direct split-KV attention、共享输入 small-M
  融合、FP16 small-M LM head）。两者 worktree 干净，四臂 provenance
  audit 全部 `valid`。
- 模型与量化：`qwen2.5-0.5b-instruct-q4_k_m.gguf`（sha256 `74a4da8c…`），
  Q4_K_M → W8A16；tokenizer 来自 HF 官方仓库
  `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae55760`（sha256 `c0382117…`，
  7,031,645 bytes），与历史交叉核对值一致。
- 测量契约：本次为修正后契约的首次执行——四臂显式固定
  `TLLM_BATCH_DECODE`/`TLLM_FFI_CUDA_GRAPHS`，`env -i` 受控启动，
  环境回写 `run_metadata.json`/provenance/server log，CUDA arch 89 自动推导。
- 结论一句话：**在当前 HEAD、RTX 4090、closed-loop c1–c8、work 数据集
  下，graph-batch 相对强基线 graph-scalar 吞吐 c2 +40.2%、c4 +63.5%、
  c8 +88.3%，c1 持平（同一执行路径）；且 eager 域对照显示 c8 处批量收益
  已完全覆盖 CUDA graph 的 launch 消除收益（graph-batch ≈ eager-batch）。**

## 臂定义

| 臂 | env | 说明 |
|---|---|---|
| eager-scalar | `TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=0` | 机制对照下界 |
| eager-batch | `TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=1` | 批量收益隔离 |
| graph-scalar | `TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=0` | 强基线 |
| graph-batch | `TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=1` | 当前默认形态 |

固定 `PAGED_SERVING_TINY_LLM_MAX_SEQS=8`；每臂 closed concurrency
1/2/4/8 × work × 3 重复 × 64 请求 × warmup 30s × max_tokens 128。

## 吞吐（output tok/s，3 重复中位数；全部 64/64 成功，零错误零 429）

| 并发 | eager-scalar | eager-batch | graph-scalar | graph-batch | batch/scalar(graph) |
|---|---|---|---|---|---|
| c1 | 337.4 | 337.0 | 365.9 | 364.5 | 0.996× |
| c2 | 360.2 | 535.0 | 397.7 | 557.6 | **1.402×** |
| c4 | 379.6 | 656.6 | 414.7 | 678.0 | **1.635×** |
| c8 | 386.2 | 799.0 | 423.8 | 798.0 | **1.883×** |

重复间极差普遍 1–3%（唯 graph-batch c2 r2 525.9 偏低约 6%，
c8 r3 813.9 偏高约 2%），改善幅度远超重复噪声。

## TPOT p50（ms，3 重复均值）

| 并发 | eager-scalar | eager-batch | graph-scalar | graph-batch |
|---|---|---|---|---|
| c1 | 2.22 | 2.22 | 1.99 | 1.99 |
| c2 | 4.00 | 2.19 | 3.54 | 2.01 |
| c4 | 7.51 | 3.04 | 6.60 | 2.85 |
| c8 | 14.59 | 3.96 | 12.77 | 3.76 |

graph-batch c8 TPOT p50 较 graph-scalar 降低 70.6%（3.76 vs 12.77ms）。

## TTFT p95（ms，3 重复均值）

| 并发 | eager-scalar | eager-batch | graph-scalar | graph-batch |
|---|---|---|---|---|
| c1 | 104.2 | 104.3 | 104.2 | 111.6 |
| c2 | 229.4 | 218.4 | 221.7 | 237.4 |
| c4 | 434.2 | 418.9 | 432.5 | 423.0 |
| c8 | 889.9 | 823.8 | 862.6 | 842.5 |

TTFT p95 全部单元格臂间差异 ≲7%，无 >10% 回退；c8 处批量臂略优
（队列消化更快）。

## 机制解读

1. **批量收益在闭环 serving 中是真实且巨大的**：eager 域内批量相对逐序列
   c2 +48.6%、c4 +73.0%、c8 +106.9%；graph 域内 c2 +40.2%、c4 +63.5%、
   c8 +88.3%。权重读取摊薄（small-M GEMM 融合 + 批量 attention）在真实
   调度闭环中完整保留。
2. **CUDA graph 的边际收益被批量吃掉**：scalar 域内 graph 收益
   c1 +8.5%、c8 +9.7%（365.9/337.4、423.8/386.2）；但 batch 域内
   c8 处 graph-batch 与 eager-batch 持平（798.0 vs 799.0，−0.1%），
   仅 c2/c4 有 3–4% 差异——批量 kernel 变大后 launch 开销占比自然缩小。
3. **scalar 路径几乎不随并发 scaling**：graph-scalar c1→c8 仅
   366→424（+16%），逐序列 decode 在带宽 bound 下没有并发红利；
   批量臂 c1→c8 为 365→798（+119%）。
4. **c1 严格持平**：graph-batch/graph-scalar = 0.996×，B=1 回落逐序列
   路径，验证门控正确、无低并发回退。

## 与既有证据的关系

- **FFI harness 对照**：tiny-llm 固定 B=8 FFI harness batch/row 步延比
  3.789×；本次 serving 闭环 c8 吞吐比 1.883×。方向一致、幅度收窄符合
  预期——serving 含 prefill、调度、采样、HTTP 等批量路径外开销。
  两者口径不同，不能用 FFI 数字直接预测 serving 收益。
- **RTX 5070 Ti 旧结果对照**（旧 tiny-llm commit，机制对照而非排名）：
  当时 graph-batch c8 仅 +24.8% 且 B=2 出现回退，故批量门收窄为 {4,8}
  且默认关闭。当前 HEAD 在 RTX 4090 上 c2 即 +40.2% 无回退——差异来自
  其后合入的批量 scatter、批量 split-KV attention 与 small-M 融合，
  不能归因于硬件差异（未做跨 GPU 同 commit 对照）。

## 收敛与正确性

- 成功率：48/48 run 全部 100%（64/64），无 429、无其他错误。
- 重复收敛门：唯一 non_converged 单元格为 graph-batch c2 的
  `ttft_p95_ms`（队尾噪声，基线臂历史同样出现）；吞吐与成功请求速率
  全部 converged。
- token checksum 为 canary 级别，不等于完整 logits 证明。

## 已知限制

- 单模型（Qwen2.5-0.5B Q4_K_M）、单数据集（work）、单硬件（RTX 4090）、
  closed-loop 到达；不能外推生产 SLO、Poisson 到达、其他模型/GPU
  或更长上下文。
- `PAGED_SERVING_TINY_LLM_MAX_SEQS=8` 固定，更大批量未测。
- 并发 2–8 之外的插值点未测；c2 与 c1 之间存在批量门边界行为未刻画。
- 发压与被测同机，c8 高吞吐下 CPU 发压开销未单独归因。

## 产物索引

- 每臂：`per_request.jsonl`/`summary.json`/`run_metadata.json` × 12 run、
  `server.log`、`provenance.json`、`provenance_audit.json`（均 valid）、
  `summary_table.csv`、`throughput_by_concurrency.png`、`ttft_by_concurrency.png`
- 根目录：`ab_summary.csv`（全量数字）
- 复现：`benchmarks/serving/README.md` 的 DEV-13/14 驱动说明，
  `dev13_ab.sh` 默认四臂。
