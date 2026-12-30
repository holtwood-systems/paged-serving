# paged-serving

paged-serving 是一个用 Rust 编写的学习型 LLM serving 控制面。它的重点不是 CUDA kernel，而是请求生命周期：Paged KV、continuous batching、准入控制、取消、慢消费者背压和 OpenAI 兼容 API。

默认后端是确定性的 CPU 参考执行器（随机初始化的小模型），适合测试和 CI；启用 `tiny-llm` feature 后，可以通过 C ABI 接入真实 CUDA 数据面 [tiny-llm](https://github.com/holtwood-systems/tiny-llm)。

项目状态：**active**。控制面核心已经稳定，serving 评测和跨引擎验证仍在继续。它不是生产级推理服务。

## 架构

```text
HTTP / OpenAI API / SSE
        │
        ▼
InferenceEngine
  ├─ tokenizer adapter（Simple / HuggingFace JSON）
  ├─ scheduler（prefill / decode / pending）
  ├─ KV cache manager（BlockPool + PageTable）
  └─ executor trait
       ├─ CPU reference executor（默认）
       └─ tiny-llm executor（feature = tiny-llm）
```

分页 KV 策略下，控制面会把每个序列的 `block_tables` 传给 tiny-llm。资源守恒、取消后回收和终态复用都有测试覆盖。

## 已实现

- Paged KV：固定大小 block、页表映射、资源守恒检查
- continuous batching：每步动态组合 prefill 和 decode
- 三层准入控制：参数校验、批次预算、内存水位线；过载返回 429
- 优先级调度：高优先级请求先调度，同级按提交顺序
- 请求取消和慢消费者隔离：SSE 中断后释放资源
- OpenAI 兼容接口：`/v1/completions`、`/v1/chat/completions`、SSE
- Prometheus 格式 `/metrics`、健康检查和就绪检查
- CPU reference 后端与 tiny-llm CUDA 后端
- 单元、集成、属性和 server integration 测试

## 快速开始

要求 Rust 1.88+，推荐使用 Linux。

```bash
git clone https://github.com/holtwood-systems/paged-serving.git
cd paged-serving

cargo build --release
cargo test --locked
```

启动服务：

```bash
./target/release/paged-serving --serve
```

调用 OpenAI 兼容接口：

```bash
curl http://127.0.0.1:3000/v1/completions \
  -H "content-type: application/json" \
  -d '{"model":"paged-serving","prompt":"Hello","max_tokens":8}'
```

默认 `SimpleTokenizer` 只支持 ASCII；中文等真实文本应通过 `--tokenizer <tokenizer.json>` 使用 HuggingFace tokenizer。CPU reference 后端只支持 greedy 参数，不支持的采样参数会显式报错。

## 接入 tiny-llm

需要先构建 tiny-llm，并准备 GGUF 模型和匹配的 `tokenizer.json`：

```bash
TINY_LLM_DIR=../tiny-llm/build cargo build --locked --release --features tiny-llm

./target/release/paged-serving --serve --backend tiny-llm \
  --model-path ../models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --tokenizer ../models/tokenizer.json
```

真实后端的功能测试需要额外环境变量，并串行运行；路径按实际 checkout 调整：

```bash
export PSERV_TOKENIZER_JSON=../models/tokenizer.json
export PSERV_TOKENIZER_FIXTURE=../tiny-llm/tests/data/tokenizer_fixture.json

cmake --build ../tiny-llm/build --target tiny_llm --parallel 2
export TINY_LLM_DIR=../tiny-llm/build
export TINY_LLM_MODEL=../models/qwen2.5-0.5b-instruct-q4_k_m.gguf
export PAGED_SERVING_TINY_LLM_STRATEGY=1
export PAGED_SERVING_TINY_LLM_MAX_SEQS=4
export PAGED_SERVING_TINY_LLM_DECODE_RESERVE=512

cargo test --locked --features tiny-llm \
  --test tiny_llm_backend --test tiny_llm_text_e2e --test tokenizer_real_diff \
  -- --include-ignored --test-threads=1
```

默认 `cargo test` 不覆盖这些 GPU 用例。更多评测命令见 [`BENCHMARKS.md`](BENCHMARKS.md)。

## 评测证据

所有 serving 结果都以结果包形式归档，入口页不逐项铺开。当前最值得看的几份是：

- [RTX 4090 batch decode 四臂矩阵](benchmarks/serving/results/2026-11-29-RTX4090-current-dev13/report.md)：graph-batch 相对强基线 graph-scalar 吞吐 c2 +40.2%、c4 +63.5%、c8 +88.3%，c1 持平；48/48 run 成功且零 429。
- [RTX 4090 permuted vec4 复测](benchmarks/serving/results/2026-11-30-RTX4090-permuted-dev13/report.md)：W8A16 布局优化在 serving 闭环中继续提升吞吐/TPOT，幅度与 FFI 静态证据一致。
- [RTX 4090 attention K-row vec8 配对验证](benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/report.md)：decode TPOT p50 在 c1–c8 下降 1.7%–2.9%；c8 吞吐噪声被明确标为未分辨，而不是包装成回归或收益。
- [故障注入结果](tests/evidence/2026-11-06-fault-injection/README.md)：覆盖并发 flood、SSE 中途断开、慢消费者和混合流量；曾抓出调度器并发上限与后端容量未联动的问题。

结果索引和审计规则见 [`BENCHMARKS.md`](BENCHMARKS.md)。这些数字只适用于对应模型、硬件、commit 和负载，不代表通用容量。

## 当前边界

- 没有抢占：不支持 vLLM 式 swap / preempt-resume。
- 没有 chunked prefill 和 prefix caching。
- tiny-llm 已在受限 decode-only 集合内执行行批量前向：策略 1、`logprobs_k == 0` 且通过校验的 decode-only 行数为 {2,4,8} 时，层主体投影按 batch 合并；当前 FFI 固定行 stride 视图下 K/V scatter 与默认 direct+split-KV attention 也按行合并。prefill、logprobs、策略 2 调用、其他行数仍回退逐序列；非默认 attention 模式只使 attention 逐行执行。因此，控制面 continuous batching 仍不等于完整 ragged batch layer compute。SSE 并发请求数与实际进入批量前向的行数可能不同。
- CPU reference 后端只用于验证调度和协议，不能产生真实吞吐结论。
- HTTP 取消发生在同步 backend step 返回后，不等价于 kernel 抢占。

这些边界是有意保留的，便于把控制面问题先验证清楚。

## 配置

常用参数包括 `--block-size`、`--max-num-blocks`、`--max-batch-size`、`--max-num-seqs`、`--max-model-len`、`--memory-threshold` 和 `--tokenizer`。完整示例见 [`config.example.json`](config.example.json)。

## 文档

- [`BENCHMARKS.md`](BENCHMARKS.md)：结果包索引与审计口径
- [`ROADMAP.md`](ROADMAP.md)：后续路线
- [`CONTRIBUTING.md`](CONTRIBUTING.md)：开发和验证流程
- [`CHANGELOG.md`](CHANGELOG.md)：变更记录

## License

[MIT](LICENSE)
