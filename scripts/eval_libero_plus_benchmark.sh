#!/usr/bin/env bash
set -euo pipefail
export UU_BENCHMARK=libero_plus
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec python -u "$UU_ROOT/scripts/eval_libero_plus_benchmark.py" "$@"
