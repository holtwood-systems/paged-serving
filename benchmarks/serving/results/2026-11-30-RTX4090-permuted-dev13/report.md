# DEV-13/14 批量 decode 端到端 A/B — RTX 4090 permuted vec4 复测

## 范围与结论

- 日期 / 硬件：2026-11-30（UTC）；NVIDIA GeForce RTX 4090 24GB（sm_89），
  driver 570.86.10，CUDA 12.8.61；发压与被测同机（127.0.0.1:3111），
  测量期间 GPU 无其他计算进程。
- 被测 commit：paged-serving `794d6cb`；tiny-llm `37ccdd8`（含两轮 w8a16
  GEMM 优化：wo/w2 列内置换向量化 + 全量推广 wq/wk/wv/w1/w3 与融合 kernel，
  均 bitwise 保持）。对照 baseline：
  `../2026-11-29-RTX4090-current-dev13`（tiny-llm `8766e49`，argmax 修复后、
  permuted 前，同一测量契约同一机型）。
- 模型与量化：`qwen2.5-0.5b-instruct-q4_k_m.gguf`（sha256 `74a4da8c…`），
  Q4_K_M → W8A16；tokenizer HF 官方 revision `7ae55760`（sha256 `c0382117…`）。
- 测量契约：与 baseline 完全相同——四臂显式固定
  `TLLM_BATCH_DECODE`/`TLLM_FFI_CUDA_GRAPHS`，`env -i` 受控启动，
  staging 防污染、逐臂 provenance。
- 结论一句话：**在 RTX 4090、closed-loop c1–c8、work 数据集下，permuted
  vec4 GEMM 优化的 serving 闭环收益与 FFI 静态预测方向与幅度一致——
  graph-batch 吞吐 c1 +18.3%、c2 +10.3%、c4 +16.1%、c8 +4.9%，TPOT p50
  c1 −20.9%、c4 −26.7%、c8 −10.6%；scalar 臂全并发 +14~17%（M=1 GEMV
  同样受益）；全部 48 run 100% 成功零错误。**

## 与 baseline 对比（output tok/s 中位数；baseline 摘自
## `2026-11-29-RTX4090-current-dev13/ab_summary.csv`）

### graph-batch（当前默认形态）

| 并发 | baseline tok/s | 本轮 tok/s | 吞吐变化 | baseline TPOT p50 | 本轮 TPOT p50 | TPOT 变化 |
|---|---|---|---|---|---|---|
| c1 | 364.5 | 431.4 | **+18.3%** | 1.989 | 1.573 | **−20.9%** |
| c2 | 557.6 | 614.8 | **+10.3%** | 2.011 | 1.701 | **−15.4%** |
| c4 | 678.0 | 787.4 | **+16.1%** | 2.850 | 2.089 | **−26.7%** |
| c8 | 798.0 | 837.2 | **+4.9%** | 3.763 | 3.364 | **−10.6%** |

### graph-scalar（强基线；M=1 逐行 GEMV 同样走 permuted kernel）

| 并发 | baseline tok/s | 本轮 tok/s | 变化 |
|---|---|---|---|
| c1 | 365.9 | 428.5 | **+17.1%** |
| c2 | 397.7 | 458.7 | **+15.3%** |
| c4 | 414.7 | 474.4 | **+14.4%** |
| c8 | 423.8 | 483.9 | **+14.2%** |

### eager 域（对照）

| 并发 | eager-batch baseline→本轮 | eager-scalar baseline→本轮 |
|---|---|---|
| c1 | 337.0 → 391.3（+16.1%） | 337.4 → 392.1（+16.2%） |
| c2 | 535.0 → 577.1（+7.9%） | 360.2 → 414.0（+14.9%） |
| c4 | 656.6 → 752.6（+14.6%） | 379.6 → 429.5（+13.1%） |
| c8 | 799.0 → 817.6（+2.3%） | 386.2 → 440.0（+13.9%） |

## 与 FFI 静态证据的一致性

FFI 交替 A/B（tiny-llm `docs/performance/results/2026-11-30-rtx4090-w8a16-permuted-rollup.md`
及 oproj/down 轮报告）step time 变化：B1 累计约 −22.5%、B4 −24%、B8 −8.3%。
serving 闭环对照：c1 TPOT −20.9%、c4 −26.7%、c8 −10.6%——方向全一致、
幅度同量级。c8 吞吐收窄（+4.9%）与 FFI B8 收益最小（−1.6% 全量轮）一致：
B=8 时 wall 瓶颈已转向 attention 与 ALU-bound GEMM 残部。重复间极差
普遍 1–3%，改善幅度远超重复噪声。

## 批量收益比变化（graph-batch/graph-scalar 吞吐）

| 并发 | baseline | 本轮 |
|---|---|---|
| c2 | 1.402× | 1.340× |
| c4 | 1.635× | 1.660× |
| c8 | 1.883× | 1.730× |

倍数变化为分母（scalar）同步提速的算术效应，两臂绝对吞吐均提升；
不构成批量机制价值的削弱证据（TPOT 维度 batch 优势仍大）。

## 边界

- 仅适用于该模型/量化/数据集/硬件/并发矩阵；不外推生产 SLO、其他模型
  或 GPU、Poisson 到达。
- 与 baseline 相隔一天测量，GPU 时钟/温度状态不可控；趋势方向可信度
  高于绝对幅度。
- token checksum 为 canary 非完整 logits 证明；数值语义论证见 tiny-llm
  侧 bitwise 证据（ctest 285/285 + kernel 级逐位测试）。
