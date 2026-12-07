#!/usr/bin/env bash
set -eo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$repo/scripts/v32/a100/env.sh"
export PYTHONPATH="$repo/scripts:$CGH_ROOT/src/openpi/src:$CGH_ROOT/src/openpi/packages/openpi-client/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${DONAU_VISIBLE_DEVICES:?Request one GPU from Donau}}"
test -s "$CGH_ROOT/models/pi05_base/.transfer_verified"
work="$1"
case_table="$2"
idle_check=()
if [[ "${3:-}" == "--require-idle" ]]; then idle_check+=(--require-idle); fi
mkdir -p "$work"
test -s "$case_table"

gpu="$CUDA_VISIBLE_DEVICES"
fields=timestamp,name,memory.total,memory.used,utilization.gpu,clocks.sm,power.draw
if nvidia-smi -i "$gpu" --query-gpu="$fields" --format=csv; then
    nvidia-smi -i "$gpu" --query-gpu="$fields" --format=csv -l 2 >"$work/gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
fi

runner=(python -u "$repo/scripts/v32/a100/train.py" --root "$CGH_ROOT"
        --manifest "$CGH_ROOT/data/opoa_v32/official_mix/manifest.json"
        --mode probe --group G --probe-training-inputs)
python -u "$repo/scripts/v32/a100/probe_device.py" "${idle_check[@]}" 2>&1 | tee "$work/device.log"

run_probe() {
    local log_file="$1" trainer active pid
    shift
    "$@" > >(tee "$log_file") 2>&1 &
    trainer=$!
    if (( ${#idle_check[@]} )); then
        while kill -0 "$trainer" 2>/dev/null; do
            if ! active="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"; then
                echo "A100_GPU_CHECK_FAILED gpu=$gpu"
                kill -TERM "$trainer" 2>/dev/null || true
                wait "$trainer" || true
                return 75
            fi
            for pid in $active; do
                if [[ "$pid" =~ ^[0-9]+$ && "$pid" != "$trainer" ]]; then
                    echo "A100_GPU_BUSY gpu=$gpu foreign_pid=$pid"
                    kill -TERM "$trainer" 2>/dev/null || true
                    wait "$trainer" || true
                    return 75
                fi
            done
            sleep 5
        done
    fi
    wait "$trainer"
}

while read -r micro checkpoint precision updates kernels profile retained; do
    [[ "$micro" =~ ^[1-9][0-9]*$ && "$updates" =~ ^[1-9][0-9]*$ ]]
    (( 256 % micro == 0 && updates >= 2 ))
    [[ "$precision" == fp32 || "$precision" == tf32 ]]
    kernels="${kernels:-reference}"
    profile="${profile:-0}"
    tag="b$micro.$checkpoint.$precision.$kernels"
    extra=()
    if [[ "$precision" == tf32 ]]; then extra+=(--tf32); fi
    if [[ "$kernels" == fast || "$kernels" == fused ]]; then extra+=(--fast-kernels); fi
    if [[ "$kernels" == fused ]]; then extra+=(--fused-joint-attention); fi
    if [[ -n "$retained" ]]; then
        tag="$tag.keep$retained"
        extra+=(--keep-joint-activations "$retained")
    fi
    echo "A100_SINGLE_CASE $tag"
    if run_probe "$work/$tag.log" "${runner[@]}" --micro-batch-size "$micro" --accumulation-steps "$((256 / micro))" \
            --probe-micros "$((256 / micro))" --probe-updates "$updates" --checkpoint-blocks "$checkpoint" \
            --profile-step "$profile" "${extra[@]}"; then
        echo "A100_SINGLE_CASE_OK $tag"
    elif grep -Eiq 'CUDA out of memory|CUDNN_STATUS_ALLOC_FAILED|CUBLAS_STATUS_ALLOC_FAILED' "$work/$tag.log"; then
        echo "A100_SINGLE_CASE_OOM $tag"
    elif [[ "$kernels" == fast || "$kernels" == fused ]] && grep -qi 'No available kernel' "$work/$tag.log"; then
        echo "A100_SINGLE_CASE_KERNEL_UNAVAILABLE $tag"
    else
        exit 1
    fi
done <"$case_table"
