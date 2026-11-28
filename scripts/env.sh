#!/usr/bin/env bash
# Source before project commands; machine settings stay outside Git.
export UU_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$UU_ROOT/configs/local/machine.sh" ]]; then
    source "$UU_ROOT/configs/local/machine.sh"
fi
source "${UU_CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate uu
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$UU_ROOT/cache/huggingface"
export HF_LEROBOT_HOME="$UU_ROOT/data/lerobot"
export OPENPI_DATA_HOME="$UU_ROOT/cache/openpi"
export UV_CACHE_DIR="$UU_ROOT/cache/uv"
export PIP_CACHE_DIR="$UU_ROOT/cache/pip"
export XDG_CACHE_HOME="$UU_ROOT/cache"
export MPLCONFIGDIR="$UU_ROOT/cache/matplotlib"
export NUMBA_CACHE_DIR="$UU_ROOT/cache/numba"
export TORCH_HOME="$UU_ROOT/cache/torch"
export CUDA_CACHE_PATH="$UU_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$UU_ROOT/cache/triton"
export TMPDIR="$UU_ROOT/tmp"
export UU_BENCHMARK="${UU_BENCHMARK:-libero_plus}"
case "$UU_BENCHMARK" in
    libero) _uu_libero=LIBERO; export LIBERO_CONFIG_PATH="$UU_ROOT/configs/libero_original" ;;
    libero_plus) _uu_libero=LIBERO-plus; export LIBERO_CONFIG_PATH="$UU_ROOT/configs/libero" ;;
    *) echo "Unknown UU_BENCHMARK: $UU_BENCHMARK" >&2; return 1 ;;
esac
export WANDB_MODE=disabled
export WANDB_DIR="$UU_ROOT/logs/wandb"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# Do not prepend all of conda/lib: it conflicts with system libffi on 3090.
export LD_LIBRARY_PATH="$UU_ROOT/assets/system/usr/lib/x86_64-linux-gnu:$UU_ROOT/assets/compiler-runtime"
if [[ -f "$UU_ROOT/assets/nvidia-egl/10_nvidia.json" ]]; then
    export LD_LIBRARY_PATH="$UU_ROOT/assets/nvidia-egl/lib:$LD_LIBRARY_PATH"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$UU_ROOT/assets/nvidia-egl/10_nvidia.json"
else
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
export MAGICK_CONFIGURE_PATH="$UU_ROOT/assets/system/etc/ImageMagick-6"
export MAGICK_HOME="$UU_ROOT/assets/system"
_uu_coders=("$UU_ROOT"/assets/system/usr/lib/x86_64-linux-gnu/ImageMagick-*/modules-Q16/coders)
if [[ -d "${_uu_coders[0]}" ]]; then export MAGICK_CODER_MODULE_PATH="${_uu_coders[0]}"; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${UU_DEFAULT_GPU:-0}}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${UU_DEFAULT_EGL_GPU:-0}}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"
export JAX_COMPILATION_CACHE_DIR="$UU_ROOT/cache/jax"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
# LIBERO and LIBERO-Plus share the same Python namespace: choose exactly one.
export PYTHONPATH="$UU_ROOT/scripts:$UU_ROOT/code/openpi:$UU_ROOT/code/$_uu_libero"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$WANDB_DIR"
unset _uu_coders _uu_libero
cd "$UU_ROOT"
