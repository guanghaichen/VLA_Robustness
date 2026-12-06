#!/usr/bin/env bash
# Source this from the login node or inside a Donau allocation.
export CGH_ROOT="${CGH_ROOT:-/home/dallgdaxrjxylhlsktzu/dlcs-share33/cgh}"
legacy="/home/share/dallgdaxjsjxyuan/home/art21cn/Application/pt2.0"
prefix="$CGH_ROOT/envs/uu"
source /home/share/dallgdaxjsjxyuan/home/art21cn/anaconda3/etc/profile.d/conda.sh
conda activate "$prefix"
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$legacy/cuda/lib:$legacy/cuda-11.7/lib64:$prefix/lib"
export PYTHONPATH="$CGH_ROOT/src/VLA_Robustness/scripts:$CGH_ROOT/src/openpi/src:$CGH_ROOT/src/openpi/packages/openpi-client/src"
export OPENPI_DATA_HOME="$CGH_ROOT/cache/openpi"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export HF_HOME="$CGH_ROOT/cache/huggingface" XDG_CACHE_HOME="$CGH_ROOT/cache"
export PIP_CACHE_DIR="$CGH_ROOT/cache/pip" TMPDIR="$CGH_ROOT/tmp"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
unset legacy prefix
