# Agent Note: RTX 4090 当前 HEAD 的 DEV-13/14 serving A/B 证据

Status: implemented

## Problem

tiny-llm 当前 HEAD（`cb92453`）的 batch decode 证据只有固定 B=8 的 FFI
harness（batch/row 步延比 3.789×），而 DEV-13/14 的 serving 证据基于旧
tiny-llm commit 且只在 RTX 5070 Ti 上。既不能从 FFI harness 外推 serving
闭环收益，也不能跨 GPU/跨 commit 套用旧结论——批量 scatter、批量
split-KV attention 与 small-M 融合都是在 DEV-13 之后合入的。

## Decision

按修正后的测量契约（见 [DEV-13 serving A/B 显式环境与 provenance 测量契约](2026-11-29-dev13-measurement-contract-env.md)）
在 RTX 4090 上执行完整四臂矩阵并原样归档：
`benchmarks/serving/results/2026-11-29-RTX4090-current-dev13/`。

- 远程精确重建：tiny-llm `cb92453` 以 `CMAKE_CUDA_ARCHITECTURES=89`
  + `BUILD_TESTS=OFF` 构建新静态库（spdlog 离线 FetchContent），
  paged-serving `72f6c40` release 以 `TINY_LLM_DIR` 指向该构建链接。
  远程 GitHub 直连不可用，用 git bundle 传输仓库、保留 commit provenance。
- tokenizer 从 HF 官方仓库 revision `7ae55760` pin 下载
  （sha256 `c0382117…`），与历史交叉核对值一致后才开测。
- 结果（全部 100% 成功、零 429）：graph-batch/graph-scalar 吞吐
  c1 0.996×、c2 1.402×、c4 1.635×、c8 1.883×；eager 域对照显示
  c8 处 graph-batch ≈ eager-batch（−0.1%），批量 kernel 变大后
  CUDA graph 的 launch 消除收益被稀释。

## Rejected alternatives

- **只用最小两臂（graph-scalar/graph-batch）**：最快得到关键对比，但
  缺少 eager 域对照就无法分离"批量收益"与"graph 收益"，机制解读会
  退化为猜测；四臂增量成本只是 wall-clock，保留完整矩阵。
- **复用远程陈旧构建产物**：`/root` 下存在旧 tiny-llm 目录，但静态库
  commit 不可考；harness 复用旧二进制已在本项目造成过无效数据，必须
  fresh clone + 精确重建。
- **ncu/nsys kernel 归因**：远程 ncu 因 ERR_NVGPUCTRPERM 不可用且无
  nsys；serving 证据优先，kernel 归因不阻塞测量（用户明示的优先级）。

## Consequences

- 结论严格限定：Qwen2.5-0.5B Q4_K_M、work 数据集、RTX 4090、
  closed-loop c1–c8、max_seqs=8；不外推生产 SLO/Poisson/其他模型/GPU。
- 与 RTX 5070 Ti 旧结果只能做机制对照：旧 commit c8 仅 +24.8% 且 c2
  回退，当前 HEAD c2 即 +40.2%——差异来自其间合入的批量优化，
  不能归因于硬件（未做同 commit 跨 GPU 对照）。
- FFI 3.789× 与 serving c8 1.883× 方向一致、幅度收窄符合预期
  （serving 含 prefill/调度/采样/HTTP 等批量路径外开销）。
