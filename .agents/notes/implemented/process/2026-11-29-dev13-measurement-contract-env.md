# Agent Note: DEV-13 serving A/B 显式环境与 provenance 测量契约

Status: implemented

## Problem

`benchmarks/serving/dev13_ab.sh` 仍沿用 DEV-13 初版契约，在当前 tiny-llm
默认值下会把名义臂测错：

1. `TLLM_BATCH_DECODE` 已默认启用，未显式设置 `TLLM_BATCH_DECODE=0` 的
   graph-scalar/eager-scalar 臂实际仍会走 batch decode。
2. 各臂未显式设置 `TLLM_FFI_CUDA_GRAPHS`，而该开关在 `tinyllm_load`
   时读取，不能靠命令行注释或运行中假设推断实际配置。
3. CUDA arch 元数据硬编码为 120；RTX 4090 正确口径是 sm_89/89，换机后
   会写出错误构建口径。
4. 关键环境只存在于驱动脚本命令行，未进入 `run_metadata.json`、
   `provenance.json` 与 `server.log` 的可审计链路；tiny-llm 已在真实
   FFI matrix 中因漏设该变量丢弃过一轮数据，serving 闭环不能重复这个错误。

## Decision

- `dev13_ab.sh` 的四个臂全部显式固定两个机制开关：
  eager-scalar/graph-scalar 使用 `TLLM_BATCH_DECODE=0`，
  eager-batch/graph-batch 使用 `TLLM_BATCH_DECODE=1`；eager 两臂使用
  `TLLM_FFI_CUDA_GRAPHS=0`，graph 两臂使用 `TLLM_FFI_CUDA_GRAPHS=1`。
  默认矩阵包含四臂，可用 `ARMS` 环境变量裁剪；默认 CUDA arch 从
  `nvidia-smi compute_cap` 推导，也可用第四个位置参数或 `CUDA_ARCHS`
  覆盖。
- 服务器用 `env -i` 加受控白名单启动，只保留 `PATH`/`HOME`/可选
  `LD_LIBRARY_PATH` 与显式实验变量，避免调用 shell 中未声明的
  `TLLM_*`/`PAGED_SERVING_*` 污染环境臂。
- `run_sweep.sh` 新增可重复 `--server-env KEY=VALUE`：写入每次 run 的
  `run_metadata.json` 顶层 `environment` 对象；`validate_results.py`
  校验该对象类型，并把它纳入同系列重复兼容性签名。历史包没有该字段时
  按空对象处理，不回填、不改写历史。
- `dev13_ab.sh` 在每个臂的 `server.log` 头部写入臂名、完整启动命令、
  显式环境与 CUDA arch；sweep 后自动生成该臂 `provenance.json`，记录
  双仓 commit、模型/tokenizer 路径+bytes+SHA-256、GGUF 几何、硬件、
  启动命令、server log、ready 时间与显式环境，并运行
  `audit_provenance.py --check-files` 做结构门禁。dirty worktree 经
  `ALLOW_DIRTY=1` 放行时 provenance `status` 写 `unverified`，不能冒充
  正式证据。

## Alternatives considered

- **只改 `dev13_ab.sh`，不扩展 `run_metadata.json`/校验器**——改动最小，
  也足以跑本次实验；但环境只能靠人工核对 server log，无法让重复兼容性
  检查机器化，下一代实验仍可能混用隐式配置，否决。
- **沿用调用 shell 环境并只覆盖两个变量**——最贴近手工操作，启动也少
  一层；但其他 `TLLM_*` 变量会静默泄漏进被测服务器，证据无法证明臂间
  差异只来自声明变量，否决。
- **继续硬编码目标卡 arch**——对单次 RTX 4090 实验最直接；但同一脚本
  已在 5070 Ti 上使用过，硬编码会把错误硬件口径写进正式 metadata，
  否决。
- **provenance 仍由人工后补**——历史 DEV-13/14 采用此路，短期省事；
  但环境、命令与 ready/mem 观测容易漏项，且 dirty/unverified 状态依赖
  手工自律，否决。

## Consequences

- 四个 A/B 臂的标量/批量与 eager/graph 配置在启动命令、server log、
  run metadata、provenance 四处一致可审计；同系列重复若混入不同
  `environment`，语义校验直接拒绝。
- `env -i` 使实验不再继承调用 shell 的隐藏 `TLLM_*` 配置；代价是若将来
  后端依赖新的运行时环境变量，必须显式加入脚本白名单，否则会表现为
  启动失败而不是静默继承。
- 自动 provenance 让正式包门禁前置到采集脚本；代价是 `dev13_ab.sh`
  需要解析 GGUF metadata 中的 architecture，脚本比原先更长，但避免把
  模型几何硬编码进实验驱动。
- 该改动只修正测量契约，不产生也不声称任何 serving 性能收益。

## Verification

- `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s benchmarks/serving -p 'test_*.py' -v`
- `python3 benchmarks/serving/validate_results.py --formal benchmarks/serving/results/2026-09-07-RTX3060Laptop-paged-serving-p2-batch-postprocess-streaming`
- `npm run verify-notes`
