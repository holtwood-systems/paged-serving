#!/usr/bin/env bash
# DEV-13/14 批量 decode 端到端 A/B 驱动。
#
# 四个臂全部显式固定机制开关，避免受 tiny-llm 默认值变化影响：
#   eager-scalar : TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=0
#   eager-batch  : TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=1
#   graph-scalar : TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=0
#   graph-batch  : TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=1
#
# 用法:
#   dev13_ab.sh <MODEL> <TOKENIZER> <RESULTS_ROOT> [CUDA_ARCHS]
#
# 可选环境变量：
#   ARMS          默认 "graph-scalar graph-batch eager-scalar eager-batch"
#   PORT          默认 3111
#   CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER 如已设置则原样传给服务
#   CUDA_ARCHS    CUDA arch 元数据；缺省从 nvidia-smi compute_cap 推导
#   TINY_LLM_REPO tiny-llm git 仓库（默认 ../../../tiny-llm，相对本脚本目录）
#   ALLOW_DIRTY=1 放行 dirty worktree；provenance status 将写 unverified
#   BACKEND_QUANT 默认 W8A16
#   TOKENIZER_SOURCE_URL / TOKENIZER_SOURCE_REVISION  tokenizer 来源记录
#   PROVENANCE_NOTES     追加到 provenance notes 的说明
#
# 测量先写入仓库外 staging 目录，全部臂完成后再复制到 RESULTS_ROOT；这样
# 后续臂的 dirty 检查不会被前一臂尚未提交的结果文件污染。RESULTS_ROOT
# 已存在时直接拒绝，绝不覆盖历史结果。
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "用法: $0 <MODEL> <TOKENIZER> <RESULTS_ROOT> [CUDA_ARCHS]" >&2
    exit 2
fi

MODEL="$(realpath -m "$1")"
TOKENIZER="$(realpath -m "$2")"
ROOT="$(realpath -m "$3")"
[[ -f "$MODEL" ]] || { echo "模型不存在: $MODEL" >&2; exit 2; }
[[ -f "$TOKENIZER" ]] || { echo "tokenizer 不存在: $TOKENIZER" >&2; exit 2; }
if [[ -e "$ROOT" ]]; then
    echo "结果根已存在，拒绝覆盖: $ROOT" >&2
    exit 2
fi

cd "$(dirname "$0")"

# 多卡时按服务 PID 查询，不能用 CUDA 逻辑序号猜测 nvidia-smi 的物理序号。
server_gpu_uuid() {
    local uuid
    uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" || return 1
    if [[ "$uuid" == *$'\n'* ]]; then
        uuid="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits |
            awk -F', *' -v pid="$1" '$1 == pid {print $2}' | sort -u)" || return 1
    fi
    [[ "$uuid" =~ ^GPU-[[:xdigit:]-]+$ ]] || return 1
    printf '%s\n' "$uuid"
}

CUDA_ARCHS_VALUE="${4:-${CUDA_ARCHS:-}}"
RUN_GPU=""

ARMS="${ARMS-graph-scalar graph-batch eager-scalar eager-batch}"
PORT="${PORT:-3111}"
TINY_LLM_REPO="$(realpath -m "${TINY_LLM_REPO:-../../../tiny-llm}")"
BACKEND_QUANT="${BACKEND_QUANT:-W8A16}"
SERVER="$(realpath -m ../../target/release/paged-serving)"

[[ -x "$SERVER" ]] || { echo "paged-serving release 二进制不存在或不可执行: $SERVER" >&2; exit 2; }
git -C "$TINY_LLM_REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
    echo "TINY_LLM_REPO 不是 git worktree: $TINY_LLM_REPO" >&2; exit 2;
}
python3 -c 'import matplotlib' 2>/dev/null || {
    echo "python3 缺少 matplotlib；plots.py 是正式产物门禁，先安装后再测量" >&2
    exit 2
}

arm_env() {
    case "$1" in
        eager-scalar) printf '%s\n' 'TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=0' ;;
        eager-batch)  printf '%s\n' 'TLLM_FFI_CUDA_GRAPHS=0 TLLM_BATCH_DECODE=1' ;;
        graph-scalar) printf '%s\n' 'TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=0' ;;
        graph-batch)  printf '%s\n' 'TLLM_FFI_CUDA_GRAPHS=1 TLLM_BATCH_DECODE=1' ;;
        *) return 1 ;;
    esac
}

read -r -a arms <<< "${ARMS//$'\n'/ }"
(( ${#arms[@]} > 0 )) || { echo "ARMS 至少需要一个实验臂" >&2; exit 2; }
declare -A seen_arms=()
for arm in "${arms[@]}"; do
    if ! arm_env "$arm" >/dev/null; then
        echo "未知臂: $arm（可选 eager-scalar/eager-batch/graph-scalar/graph-batch）" >&2
        exit 2
    fi
    if [[ -v seen_arms[$arm] ]]; then
        echo "重复实验臂: $arm" >&2
        exit 2
    fi
    seen_arms[$arm]=1
done

wait_ready() { # $1=log $2=pid
    local log="$1" pid="$2"
    for _ in $(seq 1 300); do
        grep -q "Engine ready" "$log" 2>/dev/null && return 0
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "server 启动后退出: $log" >&2
            cat "$log" >&2 || true
            return 1
        fi
        sleep 1
    done
    echo "server not ready: $log" >&2
    return 1
}

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/dev13-ab.XXXXXX")"
SERVER_PID=""
cleanup_server() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup_server EXIT
echo "测量 staging（成功完成后复制到最终结果根）: $STAGING"
echo "arms: $ARMS"

run_arm() { # $1=arm-name
    local arm="$1"
    local env_spec
    env_spec="$(arm_env "$arm")"
    local -a pairs=()
    read -r -a pairs <<< "$env_spec"
    local -a server_env=(PAGED_SERVING_TINY_LLM_MAX_SEQS=8 "${pairs[@]}")
    if [[ -v CUDA_VISIBLE_DEVICES ]]; then server_env+=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"); fi
    if [[ -v CUDA_DEVICE_ORDER ]]; then server_env+=("CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"); fi
    local dir="$STAGING/$arm" log="$STAGING/$arm/server.log"
    mkdir -p "$dir"

    # env -i 隔离调用 shell 的隐式 TLLM_*/PAGED_SERVING_* 环境；只保留进程
    # 启动必需的白名单变量和本臂显式实验变量。
    local -a launch_env=(env -i "PATH=$PATH" "HOME=${HOME:-/tmp}")
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        launch_env+=("LD_LIBRARY_PATH=$LD_LIBRARY_PATH")
    fi
    launch_env+=("${server_env[@]}")

    local start_epoch end_epoch ready_after observed_mem
    start_epoch=$(date +%s)
    {
        echo "# dev13_ab arm=$arm"
        echo "# started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf '# launch:'
        printf ' %q' "${launch_env[@]}" "$SERVER" --serve \
            --backend tiny-llm --model-path "$MODEL" --port "$PORT" \
            --tokenizer "$TOKENIZER"
        printf '\n'
    } > "$log"
    "${launch_env[@]}" "$SERVER" --serve \
        --backend tiny-llm --model-path "$MODEL" --port "$PORT" \
        --tokenizer "$TOKENIZER" >> "$log" 2>&1 &
    local pid=$!
    SERVER_PID="$pid"
    wait_ready "$log" "$pid"
    end_epoch=$(date +%s)
    ready_after=$((end_epoch - start_epoch))
    local gpu cap
    gpu="$(server_gpu_uuid "$pid")" || { echo "无法确认服务 PID $pid 使用的唯一 GPU" >&2; return 1; }
    if [[ -n "$RUN_GPU" && "$gpu" != "$RUN_GPU" ]]; then
        echo "A/B 设备不一致: $RUN_GPU / $gpu" >&2
        return 1
    fi
    RUN_GPU="$gpu"
    if [[ -z "$CUDA_ARCHS_VALUE" ]]; then
        cap="$(nvidia-smi --id="$gpu" --query-gpu=compute_cap --format=csv,noheader)"
        CUDA_ARCHS_VALUE=${cap//./}
        [[ "$CUDA_ARCHS_VALUE" =~ ^[0-9]+$ ]] || { echo "无法推导 CUDA arch；请显式传第 4 参数或 CUDA_ARCHS" >&2; return 1; }
    fi
    echo "# gpu_uuid=$gpu cuda_archs=$CUDA_ARCHS_VALUE" >> "$log"
    observed_mem=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$observed_mem" =~ ^[0-9]+$ ]] || { echo "无法观测 GPU 显存" >&2; return 1; }

    local -a sweep_args=(
        --base-url "http://127.0.0.1:$PORT" --engine paged-serving
        --model paged-serving --model-path "$MODEL"
        --tokenizer "$TOKENIZER" --backend-quant "$BACKEND_QUANT" --cuda-archs "$CUDA_ARCHS_VALUE"
        --modes closed --concurrencies "1 2 4 8" --datasets work
        --results-dir "$dir" --tiny-llm-dir "$TINY_LLM_REPO" --gpu-uuid "$gpu"
    )
    if [[ "${ALLOW_DIRTY:-0}" == "1" ]]; then
        sweep_args+=(--allow-dirty)
    fi
    local pair
    for pair in "${server_env[@]}"; do
        sweep_args+=(--server-env "$pair")
    done
    ./run_sweep.sh "${sweep_args[@]}"

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    SERVER_PID=""
    sleep 2

    local -a provenance_args=(
        --arm-dir "$dir" --metadata "$dir/metadata.json" --arm "$arm"
        --model "$MODEL" --tokenizer "$TOKENIZER"
        --server "$SERVER" --port "$PORT" --cuda-archs "$CUDA_ARCHS_VALUE"
        --sweep-inputs ../../target/release/loadgen datasets/synth/work.jsonl
        --backend-quant "$BACKEND_QUANT"
        --ready-after-s "$ready_after" --observed-gpu-mem-mib "$observed_mem"
    )
    for pair in "${server_env[@]}"; do
        provenance_args+=(--env "$pair")
    done
    if [[ -n "${TOKENIZER_SOURCE_URL:-}" ]]; then
        provenance_args+=(--tokenizer-source-url "$TOKENIZER_SOURCE_URL")
    fi
    if [[ -n "${TOKENIZER_SOURCE_REVISION:-}" ]]; then
        provenance_args+=(--tokenizer-source-revision "$TOKENIZER_SOURCE_REVISION")
    fi
    if [[ -n "${PROVENANCE_NOTES:-}" ]]; then
        provenance_args+=(--notes "$PROVENANCE_NOTES")
    fi
    python3 dev13_provenance.py "${provenance_args[@]}"
    python3 audit_provenance.py --json --check-files "$dir" > "$dir/provenance_audit.json"
    python3 plots.py "$dir"
    echo "✓ $arm 完成"
}

for arm in "${arms[@]}"; do
    run_arm "$arm"
done

mkdir -p "$ROOT"
cp -a "$STAGING/." "$ROOT/"
rm -rf -- "$STAGING"
echo "DEV-13/14 sweep complete: $ROOT"
