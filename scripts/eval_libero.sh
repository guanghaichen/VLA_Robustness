#!/usr/bin/env bash
set -euo pipefail
export UU_BENCHMARK="${1:-libero}"
if [[ $# -gt 0 ]]; then shift; fi
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec python -u "$UU_ROOT/scripts/eval_libero.py" "$@"
