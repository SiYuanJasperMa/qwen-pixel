#!/usr/bin/env bash
set -euo pipefail
: "${SFT_PYTHON:?Set the validated framework Python executable}"
: "${MODEL_DIR:?Set the pinned native Qwen4 directory}"
: "${DATA_FILE:?Set the frozen converted train or smoke64 file}"
: "${OUTPUT_DIR:?Set a fresh cloud checkpoint directory}"
: "${SFT_RUNTIME:?Set a cloud runtime/cache directory}"
: "${QWEN_PIXEL_CODE_RELEASE:?Set the fixed code release}"
: "${QWEN_PIXEL_MAIN_PLAN:?Set the authorized main experiment manifest}"
export PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_CACHE="${SFT_RUNTIME}/datasets"
export HF_HOME="${SFT_RUNTIME}/hf"
export MODELSCOPE_CACHE="${SFT_SHARED_MODELSCOPE_CACHE:-${SFT_RUNTIME}/modelscope}"
export XDG_CACHE_HOME="${SFT_RUNTIME}/cache"
export TRITON_CACHE_DIR="${SFT_RUNTIME}/triton"
export TORCH_EXTENSIONS_DIR="${SFT_RUNTIME}/torch_extensions"
# Unix sockets used by dataset workers have a 108-byte path limit; keep IPC on a short local path.
export TMPDIR="${SFT_TMPDIR:-/tmp/qsft_$$}"
mkdir -p "$TMPDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_CUMEM_ENABLE=0
export OMP_NUM_THREADS=8
export IMAGE_MAX_TOKEN_NUM=256
export IMAGE_MIN_TOKEN_NUM=256
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_VISIBLE_DEVICES="${SFT_GPUS:-0,1,2,3,4,5,6,7}"
# The node image ships an older CUDA 12.9 compat libcuda in the loader cache. Keep our
# CUDA 13 compat libraries on local disk (dereferenced) so the loader never falls back.
if [ -n "${SFT_CUDA_COMPAT:-}" ]; then
    LOCAL_COMPAT="${SFT_LOCAL_COMPAT:-/tmp/qwen4_cuda_compat_$(id -u)_$$}"
    trap 'rm -rf "$LOCAL_COMPAT" "$TMPDIR"' EXIT
    mkdir -p "$LOCAL_COMPAT"
    for attempt in 1 2 3 4 5; do cp -fL "${SFT_CUDA_COMPAT}"/*.so* "$LOCAL_COMPAT"/ 2>/dev/null && break; sleep 2; done
    [ "$(ls "$LOCAL_COMPAT"/libcuda.so.1 "$LOCAL_COMPAT"/libnvidia-ptxjitcompiler.so.1 2>/dev/null | wc -l)" = 2 ] || { echo "CUDA compat staging failed" >&2; exit 1; }
    export LD_LIBRARY_PATH="${LOCAL_COMPAT}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
"${SFT_PYTHON}" -c 'import os, torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 8, "eight CUDA GPUs must be visible before launch"; print("preflight", torch.cuda.get_device_name(0), torch.cuda.device_count(), flush=True)'
# Hub-kernel kernelization rejects the meta-device weights used by FSDP2 on non-main ranks.
# Preload the environment's cuDNN so the node's older system copy cannot be picked up.
if [ -n "${SFT_LD_PRELOAD:-}" ]; then export LD_PRELOAD="${SFT_LD_PRELOAD}${LD_PRELOAD:+:$LD_PRELOAD}"; fi
export USE_HUB_KERNELS=0
export NGRAM_EMBEDDING_CPU_OFFLOAD=1
mkdir -p "$MODELSCOPE_CACHE" "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"
"${SFT_PYTHON}" -m torch.distributed.run --nproc_per_node=8 --master_port="${SFT_PORT:-29621}" --module swift.cli.sft \
    --model "${MODEL_DIR}" \
    --dataset "${DATA_FILE}" \
    --output_dir "${OUTPUT_DIR}" \
    --tuner_type lora \
    --model_type qwen4_moe \
    --template qwen4_moe \
    --torch_dtype bfloat16 \
    --lora_rank 128 \
    --lora_alpha 256 \
    --lora_dropout 0.0 \
    --target_modules all-linear \
    --freeze_llm false \
    --freeze_vit false \
    --freeze_aligner false \
    --experts_impl grouped_mm \
    --attn_impl sdpa \
    --learning_rate 0.00005 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 2 \
    --max_length 8192 \
    --max_pixels 262144 \
    --enable_thinking false \
    --loss_scale default \
    --gradient_checkpointing false \
    --fsdp fsdp2 \
    --padding_free false \
    --packing false \
    --split_dataset_ratio 0 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_only_model false \
    --logging_steps 1 \
    --dataloader_num_workers 2 \
    --dataset_num_proc 4 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --seed 42 \
    --data_seed 42 \
    --report_to tensorboard \
    --callbacks qwen_pixel_main \
    --external_plugins "${QWEN_PIXEL_CODE_RELEASE}/qwen4_pixel/sft_main_callbacks.py" \
    "$@"
