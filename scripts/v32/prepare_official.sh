#!/usr/bin/env bash
set -euo pipefail

phase="${1:-all}"
if [[ $# -gt 1 || ( "$phase" != all && "$phase" != sources && "$phase" != render ) ]]; then
    echo 'Usage: prepare_official.sh [all|sources|render]' >&2
    exit 2
fi

export UU_BENCHMARK=libero
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

dataset="$UU_ROOT/data/opoa_v32"
sources="$dataset/sources"
official="$sources/official_actions"
raw="$sources/original_states"
replays="$dataset/official_replays"
shards="$dataset/official_mix"
mkdir -p "$sources"

exec 9>"$dataset/.prepare.lock"
flock -n 9

if [[ "$phase" != render ]]; then
    if [[ ! -f "$official/source_cache.json" ]]; then
        python -u -m v32.cache_official_sources \
            --downloaded "$UU_ROOT/data/lerobot/physical-intelligence/libero" \
            --official-out "$official" --raw-out "$raw"
    fi
    if [[ ! -f "$replays/sources.json" ]]; then
        python -u -m v32.align_official_replays --official-root "$official" \
            --raw-root "$raw" --out "$replays"
    fi
    echo "OFFICIAL_SOURCES_READY $replays/sources.json"
fi

if [[ "$phase" != sources ]]; then
    python "$UU_ROOT/scripts/setup_code.py" --repos LIBERO --check-only
    if [[ ! -f "$shards/verification.json" ]]; then
        python -u -m v32.prepare_data build --project "$UU_ROOT" --resume \
            --sources "$replays/sources.json" --official-root "$official" \
            --out "$shards" --egl-device "$MUJOCO_EGL_DEVICE_ID"
    fi
    echo "OFFICIAL_RGBD_READY $shards/manifest.json"
fi
