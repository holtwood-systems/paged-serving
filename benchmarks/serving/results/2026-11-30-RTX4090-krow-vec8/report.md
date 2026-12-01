# RTX 4090 attention K-row vec8 serving 验证（DEV-13/14）

## 范围与结论

- 日期 / 硬件：2026-11-30—2026-12-01（UTC）；NVIDIA GeForce RTX 4090 24GB
  （sm_89），driver 570.86.10，CUDA 12.8.61；发压与被测同机（127.0.0.1:3111），
  测量期间 GPU 无其他计算进程。
- 被测 commit：paged-serving `d47e14d`；tiny-llm vec8 `eea295c`，base
  `b16ccfd`（vec8 的直接父提交，已含 permuted vec4 GEMM）。因此本轮唯一
  实验变量是 decode attention QK 的 K 行 16B 向量加载。
- 二进制审计：base `/tmp/paged-serving-base` sha256
  `6a3a50af9fff139ae69f574109a366d7cab798d6a4efc99dadc1ddc0687a42a9`；
  vec8 `/tmp/paged-serving-vec8` sha256
  `060bdebbc1c0643f9359d49c034cd35d1869ecff782b85826b9212047787ec1f`。
  两臂分别链接独立构建的 base/vec8 `libtiny_llm.a`，不是 object 插队技巧。
- 模型与量化：`qwen2.5-0.5b-instruct-q4_k_m.gguf`（sha256 `74a4da8c…`），
  Q4_K_M → W8A16；work 数据集 prompt token min 128 / mean 189.845 /
  median 189 / max 254，decode `max_tokens=128`。
- 测量契约：graph-batch 生产默认形态，`TLLM_BATCH_DECODE=1`、
  `TLLM_FFI_CUDA_GRAPHS=1`、`PAGED_SERVING_TINY_LLM_MAX_SEQS=8` 显式固定；
  `env -i` 受控启动、30s warmup、closed c1/2/4/8、每格 64 measured
  requests、3 repeats、staging 防污染、逐臂 provenance。
- 结论一句话：**同机同日双二进制配对验证中，vec8 使 decode TPOT p50
  在 c1–c8 全部下降 1.7%–2.9%，c1–c4 output throughput 提升约 1.3%–1.4%；
  c8 throughput 受 TTFT/排队波动影响本轮为负，不作为 vec8 decode 回归证据。
  serving 级收益是小幅正收益，远小于孤立 attention kernel 的 53%——这与
  attention 只占端到端 step time 一部分、且 serving prompt 比 kernel 重点
  形状短一致。**

## 配对 graph-batch 结果（3 repeats 中位数）

原始结果：`paired-base-r1/` 与 `paired-vec8-r1/`；汇总表：`paired_summary.csv`。

| 并发 | base tok/s | vec8 tok/s | 吞吐变化 | base TPOT p50 ms | vec8 TPOT p50 ms | TPOT 变化 |
|---|---:|---:|---:|---:|---:|---:|
| c1 | 431.708 | 437.109 | **+1.25%** | 1.570884 | 1.543654 | **−1.73%** |
| c2 | 615.735 | 624.237 | **+1.38%** | 1.697750 | 1.654050 | **−2.57%** |
| c4 | 772.762 | 782.842 | **+1.30%** | 2.090928 | 2.030560 | **−2.89%** |
| c8 | 851.775 | 827.283 | **−2.88%** | 3.355937 | 3.271431 | **−2.52%** |

24/24 run 全部成功，completion token coverage 64/64，errors 为空。

## vec8 前后夹逼复现性

测量顺序实际形成 **vec8 → base → vec8**  bracket：第一轮四臂 vec8
graph-batch 在 base 配对臂之前完成， paired vec8-r1 在 base 之后完成。
两次 vec8 的 TPOT p50 中位数几乎重合（c1 1.544659 vs 1.543654ms；
c2 1.660249 vs 1.654050ms；c4 2.033334 vs 2.030560ms；c8 3.259770 vs
3.271431ms，最大偏差约 0.4%），而 base 在同一位置为 1.570884 / 1.697750 /
2.090928 / 3.355937ms。这个 bracket 强化了“decode TPOT 改善来自 vec8”
的因果解释：它不太像单向时间漂移或一次性的热状态巧合。

相反，两次 vec8 的 c8 throughput 中位数分别为 855.081 与 827.283 tok/s，
离散约 3.3%，与 base 的 851.775 tok/s 重叠/交错；这进一步说明 c8
throughput 当前主要受系统噪声支配，不能给出可靠因果方向。

## c8 throughput 为什么不作为负因果结论

c8 的 TPOT 仍稳定下降 2.52%，但 output throughput 下降 2.88%。两者不矛盾：
closed-loop throughput 包含 TTFT、prefill 排队与请求完成尾部，而本优化只影响
decode attention。该轮 vec8 c8 的 TTFT p50 中位数为 842.2ms，base 为
780.7ms；TTFT 不是被优化路径，且 c8 TTFT 在前后多轮测量中都出现过
`non_converged` 或大幅 repeat 离散，说明它主要受排队/热状态/运行顺序影响。
此外，先前未严格配对但同契约的 vec8 四臂第一轮 c8 throughput 三次为
786.1/855.1/856.8，本身也显示 c8 repeat 不稳定。

因此本报告把 **TPOT 作为 decode kernel 因果变化的主指标**，把 c1–c4 throughput
作为闭环收益的辅助证据；c8 throughput 标记为未分辨/受 TTFT 噪声支配，而不写成
“vec8 导致吞吐回归”。如需更强 c8 吞吐结论，必须做多次 base/vec8 交替整臂或
只在 decode 稳态窗口计量。

## 与 FFI / kernel 证据的一致性

tiny-llm 侧独立证据：

- 孤立 24 层 CUDA Graph attention 原型：B=8/split8 492.1→230.3µs（−53.2%），
  partial/output bitwise 相同；scalar-unroll 对照只有约 −0.9%，排除“只是
  head_dim 常量展开”的混淆。
- 真实 GGUF FFI batch decode graph-on、prompt448 交替 A/B：3.053145→2.832894
  ms/step（−7.21%，checksum 相同）。
- 本轮补充真实 GGUF FFI batch decode graph-on、prompt192（贴近 work 平均 prompt
  189.845）三组交替 A/B：base mean 2.804384ms/step，vec8 mean 2.698177ms/step，
  **−3.79%**，三组 delta 为 −3.815%/−3.742%/−3.804%，checksum 完全相同。
- serving TPOT c1–c8 下降 1.7%–2.9%，方向与 FFI 一致、幅度小于 FFI；这是合理
  稀释，因为 serving 还包含调度、HTTP/SSE、prefill 与非 attention decode kernel。

## 小形状 kernel sweep 边界

补充 `tiny_llm_kernel_bench --dpa-bench`（visible 8/32/64/128/512/1024，
block_size 16，direct/legacy/contiguous，split8）显示：生产默认
`direct_splitkv:8` 在 visible 512/1024 分别约 −14.4%/−16.2%，visible 64/128
约 −5.4%/−3.9%；visible 8/32 出现约 +6.0%/+7.1% 小幅回归（绝对差约
0.4–0.5µs/kernel）。split-KV 与非 split 的 bitwise 字段在这些几何下不总为真，
这是 split 归约顺序差异的既有语义，不是 vec8 引入的错值；`within_tolerance`
均为 true。当前 work 数据集 decode 起始 visible 均 ≥128，因此该短序列回归
不影响本轮 serving 结论，但它是后续是否做长度/shape 门控的边界证据。

## 边界

- 仅适用于该模型/量化/数据集/硬件/并发矩阵；不外推其他模型、GPU、Poisson
  到达或生产 SLO。
- base 与 vec8 是同机同日顺序整臂测量，不是逐 repeat 交织；c1–c4 throughput
  与全并发 TPOT 方向一致，但 c8 throughput 受系统噪声支配。
- token 计数与 errors 是 serving canary；数值语义主要依赖 tiny-llm 侧
  ctest、FFI checksum 与 kernel bitwise 证据。
