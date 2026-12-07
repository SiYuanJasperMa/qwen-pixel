#!/usr/bin/env bash
set -euo pipefail
: "${QWEN_VLLM_ROOTFS:?Set the pinned vLLM rootfs}"
: "${QWEN_VLLM_RUNTIME:?Set a cloud runtime directory}"
: "${QWEN_VLLM_COMPAT:?Set the verified CUDA compatibility libraries}"
LOCAL_COMPAT="/tmp/qwen_vllm_compat_$$"
IPC="/dev/shm/qw-vllm-$$"
mkdir -p "$LOCAL_COMPAT" "$IPC" "$QWEN_VLLM_RUNTIME"
trap 'rm -rf "$LOCAL_COMPAT" "$IPC"' EXIT
cp -fL "$QWEN_VLLM_COMPAT"/*.so* "$LOCAL_COMPAT"/
export LD_LIBRARY_PATH="$LOCAL_COMPAT"
export PYTHONHOME="$QWEN_VLLM_ROOTFS/usr"
export PYTHONPATH="$QWEN_VLLM_ROOTFS/usr/local/lib/python3.14/dist-packages"
export CUDA_HOME="$QWEN_VLLM_ROOTFS/usr/local/cuda-13.2"
export PATH="$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export CUDA_VISIBLE_DEVICES="${QWEN_VLLM_GPUS:-0,1,2,3,4,5,6,7}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_RPC_BASE_PATH="$IPC"
export QWEN_PIXEL_IPC_TMPDIR="$IPC"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
"$@"
