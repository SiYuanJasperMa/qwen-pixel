#!/usr/bin/env bash
set -euo pipefail
: "${SFT_PYTHON:?Set the proven ms-swift environment}"
: "${MODEL_DIR:?Set the pinned Qwen4 pretrained model}"
: "${RL_ADAPTER:?Set the exact-scope selected SFT adapter}"
: "${DATA_FILE:?Set the source-only RL dataset}"
: "${OUTPUT_DIR:?Set a new cloud output directory}"
: "${SFT_RUNTIME:?Set the cloud runtime}"
: "${QWEN_PIXEL_CODE_RELEASE:?Set the fixed RL code release}"
: "${QWEN_PIXEL_RL_PLAN:?Set the RL manifest}"
export PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME="${SFT_RUNTIME}/hf"
export MODELSCOPE_CACHE="${SFT_RUNTIME}/modelscope"
export HF_DATASETS_CACHE="${SFT_RUNTIME}/datasets"
export XDG_CACHE_HOME="${SFT_RUNTIME}/cache"
export TRITON_CACHE_DIR="${SFT_RUNTIME}/triton"
export TORCH_EXTENSIONS_DIR="${SFT_RUNTIME}/extensions"
export TMPDIR="/tmp/qrl_$$"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=8
export USE_HUB_KERNELS=0
export NGRAM_EMBEDDING_CPU_OFFLOAD=1
export IMAGE_MAX_TOKEN_NUM=256
export IMAGE_MIN_TOKEN_NUM=256
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_CUMEM_ENABLE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
LOCAL_COMPAT="/tmp/qrl_compat_$$"
mkdir -p "$TMPDIR" "$LOCAL_COMPAT" "$HF_HOME" "$MODELSCOPE_CACHE" "$TRITON_CACHE_DIR"
trap 'rm -rf "$TMPDIR" "$LOCAL_COMPAT"' EXIT
cp -fL "${SFT_CUDA_COMPAT}"/*.so* "$LOCAL_COMPAT"/
export LD_LIBRARY_PATH="$LOCAL_COMPAT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${SFT_PYTHON}" -m torch.distributed.run --nproc_per_node=8 --master_port="${SFT_PORT:-29673}" \
    --module swift.cli.rlhf \
    --rlhf_type grpo \
    --model "${MODEL_DIR}" \
    --adapters "${RL_ADAPTER}" \
    --ref_adapters "${RL_ADAPTER}" \
    --dataset "${DATA_FILE}" \
    --output_dir "${OUTPUT_DIR}" \
    --tuner_type lora \
    --model_type qwen4_moe \
    --template qwen4_moe \
    --torch_dtype bfloat16 \
    --lora_rank 128 \
    --lora_alpha 256 \
    --lora_dropout 0 \
    --freeze_llm false \
    --freeze_vit false \
    --freeze_aligner false \
    --experts_impl grouped_mm \
    --attn_impl sdpa \
    --fsdp fsdp2 \
    --fsdp_config '{"fsdp_version":2,"reshard_after_forward":false,"cpu_ram_efficient_loading":false,"auto_wrap_policy":"TRANSFORMER_BASED_WRAP","state_dict_type":"SHARDED_STATE_DICT","activation_checkpointing":true}' \
    --use_vllm false \
    --num_generations 8 \
    --temperature 0.8 \
    --top_p 1 \
    --top_k 0 \
    --repetition_penalty 1 \
    --max_completion_length 6144 \
    --max_length 16384 \
    --max_pixels 262144 \
    --enable_thinking false \
    --reward_funcs qwen_pixel_outcome \
    --reward_weights 1 \
    --learning_rate 0.000001 \
    --beta 0.01 \
    --epsilon 0.2 \
    --loss_type grpo \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --max_steps 100 \
    --warmup_steps 3 \
    --lr_scheduler_type constant_with_warmup \
    --weight_decay 0 \
    --max_grad_norm 1 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --dynamic_sample true \
    --max_resample_times 3 \
    --padding_free false \
    --packing false \
    --split_dataset_ratio 0 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 25 \
    --save_only_model false \
    --logging_steps 1 \
    --dataloader_num_workers 2 \
    --dataset_num_proc 4 \
    --seed 123 \
    --data_seed 123 \
    --report_to tensorboard \
    --callbacks qwen_pixel_rl \
    --external_plugins "${QWEN_PIXEL_CODE_RELEASE}/qwen4_pixel/rl_plugins.py" \
    "$@"
