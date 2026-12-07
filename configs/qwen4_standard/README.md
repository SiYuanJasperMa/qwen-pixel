# Qwen4 标准 SFT 配置

模型 Qwen/Qwen4-35B-A3B，revision 849378c8db0d4537b7c6731738147378729d8920。
两套配置共用冻结的 20,120 行训练样本；prepare_standard_sft.py 只转换序列化格式，保留原始答案，目标图及元数据不进入模型观察。

## LoRA

ms-swift FSDP2，8 卡，r=16 / alpha=32，BF16，global batch=8，1 epoch。
使用框架原生 qwen4_moe 模板与 grouped_mm 专家实现。视觉和投影层不被排除在 adapter 目标外。
`NGRAM_EMBEDDING_CPU_OFFLOAD=1`，底座与 PLE 表冻结，训练 adapter；不得描述成全参数训练。

## 全参数

ms-swift Megatron，TP8 / EP1 / PP1，native bridge 使用 VocabParallelEmbedding 切分约20.5B PLE表。
`NGRAM_EMBEDDING_CPU_OFFLOAD=0`，显式关闭默认冻结；语言、视觉、投影与PLE表均须可训练。
使用框架优化器 offload 降低 GPU 状态内存，BF16、global batch=8、1 epoch、LR=1e-5。
这条配置需要 Python>=3.12 的 Megatron-Core>=0.18，以及与 Torch/CUDA 相容的 Transformer Engine。

## 版本和验证

ms-swift 固定 commit 6ea06bafd7fd924ca10500e7f231b34613d436cc，当前4.6.1 wheel不包含Qwen4，不可替换使用。
Megatron bridge 必须包含 qwen4_moe alias，已发布1.7.1仅注册qwen4_exp，须使用经核对的新版固定commit。
配置文件是待实测的候选，只有真实前向、反向、更新、保存及恢复通过才能标记可用。
先在训练样本 smoke64 上验证，不使用验证集或 benchmark 目标参与训练。
不得用官方LoRA/2K长度示例的速度估计本项目全量/8K训练速度。

每100步保存模型、优化器、scheduler/RNG等恢复状态；保留日志和失败尝试。首次采用框架配置时核查完整参数计数及PLE/视觉参数更新。

## 偏大的 LoRA（秩 64）

lora_fsdp2_r64.json / .sh：秩 64、缩放系数 128，其余与秩 16 的配置相同，可训练参数约为秩 16 的四倍（约 2.5 亿）。
作为秩 16 评测结果不够时的备选，需与秩 16 使用同一数据和评测对比。
