# DEV-13/14 RTX 4090 argmax 修复后 serving A/B 复测（graph 两臂）

- 日期：2026-11-29（远程测量，UTC+8）
- 硬件：RTX 4090 24564 MiB，driver 570.86.10，CUDA 12.8，sm_89
- tiny-llm：`79aad62`（含 greedy argmax 两趟并行归约修复），paged-serving：`72f6c40`
- 模型：qwen2.5-0.5b-instruct-q4_k_m.gguf；tokenizer 来源/哈希同前包
- 方法：closed-loop c1/2/4/8 × work × 3 重复，每轮 64 请求、max_tokens 128；两臂显式 env 回写核验
- 对照基线：同机同方法前包 `2026-11-29-RTX4090-current-dev13`（tiny-llm `cb92453`，argmax 修复前）

## 结果（median of 3 repeats）

| c | 臂 | tok/s | TPOT p50 ms | TPOT p95 ms | TTFT p95 ms | 成功率 |
|---|---|---|---|---|---|---|
| 1 | graph-scalar | 383.6 | 1.86 | 1.89 | 104.6 | 100% |
| 1 | graph-batch | 382.4 | 1.87 | 1.89 | 105.5 | 100% |
| 2 | graph-scalar | 406.0 | 3.41 | 3.49 | 228.0 | 100% |
| 2 | graph-batch | 584.6 | 1.88 | 1.91 | 221.3 | 100% |
| 4 | graph-scalar | 421.6 | 6.48 | 6.55 | 422.0 | 100% |
| 4 | graph-batch | 689.3 | 2.73 | 2.84 | 428.7 | 100% |
| 8 | graph-scalar | 428.4 | 12.63 | 12.74 | 868.3 | 100% |
| 8 | graph-batch | 826.2 | 3.63 | 3.83 | 902.2 | 100% |

全部 24/24 run 100% 成功、零 429；逐臂 provenance audit 见各臂目录。

## 与修复前对照（median TPOT p50 / tok/s）

| c | 臂 | TPOT 前→后 | 变化 | tok/s 前→后 | 变化 |
|---|---|---|---|---|---|
| 1 | graph-scalar | 1.99→1.86 | −6.5% | 365.9→383.6 | +4.8% |
| 1 | graph-batch | 2.00→1.87 | −6.5% | 364.5→382.4 | +4.9% |
| 2 | graph-batch | 2.01→1.88 | −6.5% | 557.6→584.6 | +4.8% |
| 4 | graph-batch | 2.85→2.73 | −4.2% | 678.0→689.3 | +1.7% |
| 8 | graph-batch | 3.76→3.63 | −3.5% | 798.0→826.2 | +3.5% |
| 8 | graph-scalar | 12.77→12.63 | −1.1% | 423.8→428.4 | +1.1% |

## 结论（限本测量范围）

1. **FFI harness 预测的 argmax 收益在 serving 闭环中成立且幅度吻合**：c8 graph-batch TPOT −3.5%，与 FFI B=8 交替 A/B 的 −3.5% 一致；c1 TPOT −6.5%，接近 FFI B=1 的 −7.9%（serving 含调度/HTTP 等额外每 token 开销，略低合理）。
2. batch 相对 scalar 的吞吐优势在修复后保持或略增：c2 1.44×、c4 1.64×、c8 1.93×（修复前 1.40/1.64/1.88）。
3. c8 graph-scalar 改善最小（−1.1%）：scalar 模式下高并发 TPOT 由逐行串行 decode 主导，argmax 固定开销占比被稀释。
4. c8 graph-batch r2 吞吐 754.9 为离群低值（r1/r3 826.2/828.3），median 不受影响；未归因为机器噪声，未剔除。

## 边界

- 仅适用于本模型/数据集/硬件/closed c1–c8；不外推生产 SLO、Poisson 到达、其他 GPU 或模型。
- 前后两包测量相隔约 2 小时，未做交错臂间 A/B；跨包对照的混淆风险由「FFI 交替 A/B 已独立证实同幅度收益」部分缓解。
