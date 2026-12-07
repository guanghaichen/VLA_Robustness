#!/usr/bin/env bash
set -eo pipefail
root=${CGH_ROOT:-/home/dallgdaxrjxylhlsktzu/dlcs-share33/cgh}
source "$root/src/VLA_Robustness/scripts/v32/a100/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${DONAU_VISIBLE_DEVICES:?Run this on an allocated Donau GPU node}}"
mode=${1:-probe}
group=F
if [[ "$mode" == g-* ]]; then group=G; fi
mode=${mode#g-}
case "$mode" in
    probe)
        manifest="$root/data/opoa_v32/pilot_v1/manifest.json"
        run_args=()
        ;;
    train)
        manifest="$root/data/opoa_v32/official_mix/manifest.json"
        output="$root/checkpoints/opoa_v32_f_full"
        if [[ "$group" == G ]]; then output="$root/checkpoints/opoa_v4_g"; fi
        run_args=(--output "$output")
        ;;
    *) echo "Use probe or train" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
cd "$root"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
exec python -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
    "$root/src/VLA_Robustness/scripts/v32/a100/train.py" --root "$root" \
    --manifest "$manifest" --mode "$mode" --group "$group" "${run_args[@]}" "$@"
