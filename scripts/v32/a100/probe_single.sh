#!/usr/bin/env bash
set -eo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$repo/scripts/v32/a100/env.sh"
export PYTHONPATH="$repo/scripts:$CGH_ROOT/src/openpi/src:$CGH_ROOT/src/openpi/packages/openpi-client/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${DONAU_VISIBLE_DEVICES:?Request one GPU from Donau}}"
test -s "$CGH_ROOT/models/pi05_base/.transfer_verified"
work="$1"
case_table="$2"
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
while read -r micro checkpoint precision updates; do
    [[ "$micro" =~ ^[1-9][0-9]*$ && "$updates" =~ ^[1-9][0-9]*$ ]]
    (( 256 % micro == 0 && updates >= 2 ))
    [[ "$precision" == fp32 || "$precision" == tf32 ]]
    tag="b$micro.$checkpoint.$precision"
    extra=()
    if [[ "$precision" == tf32 ]]; then extra+=(--tf32); fi
    echo "A100_SINGLE_CASE $tag"
    if "${runner[@]}" --micro-batch-size "$micro" --accumulation-steps "$((256 / micro))" \
            --probe-micros "$((256 / micro))" --probe-updates "$updates" --checkpoint-blocks "$checkpoint" \
            "${extra[@]}" 2>&1 | tee "$work/$tag.log"; then
        echo "A100_SINGLE_CASE_OK $tag"
    elif grep -Eiq 'CUDA out of memory|CUDNN_STATUS_ALLOC_FAILED|CUBLAS_STATUS_ALLOC_FAILED' "$work/$tag.log"; then
        echo "A100_SINGLE_CASE_OOM $tag"
    else
        exit 1
    fi
done <"$case_table"
