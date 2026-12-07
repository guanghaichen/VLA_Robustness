#!/usr/bin/env bash
set -eo pipefail
root=${CGH_ROOT:-/home/dallgdaxrjxylhlsktzu/dlcs-share33/cgh}
source /opt/batch/cli/envs/profile.env
mode=${1:-probe}
if (( $# )); then shift; fi
case "$mode" in
    probe|g-probe) timeout=600 ;;
    train|g-train)
        test -s "$root/data/opoa_v32/official_mix/a100_verified.json"
        test -s "$root/models/pi05_base/.transfer_verified"
        timeout=0
        ;;
    *) echo "Use probe, train, g-probe or g-train" >&2; exit 2 ;;
esac
test -s "$root/configs/core_ready.json"
stamp=$(date '+%Y%m%d_%H%M%S')
exec_path="$root/src/VLA_Robustness/scripts/v32/a100/run_donau.sh"
printf -v command '%q ' bash "$exec_path" "$mode" "$@"
dsub --job_type cosched -A root.dallgdaxjsjxyuan -q root.default -n "cgh_f_${mode}_$stamp" \
    -R 'cpu=10;mem=90000;gpu=2' -N 1 -l dicp -T 0 -t "$timeout" \
    -oo "$root/logs/f_${mode}_$stamp.log" -eo "$root/logs/f_${mode}_$stamp.err" "$command"
