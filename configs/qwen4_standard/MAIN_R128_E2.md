# 下一轮主实验：Qwen4 LoRA r128，两轮

该配置以已完成的 r16/r64 标准 FSDP2 配置为基线。主实验从固定预训练权重重新开始，不从探测或旧 adapter 续训。

| 项目 | 配置 |
|---|---|
| 模型 | Qwen4-35B-A3B，revision 849378c8db0d4537b7c6731738147378729d8920 |
| 框架 | ms-swift FSDP2，固定 Swift commit 6ea06bafd7fd924ca10500e7f231b34613d436cc |
| 资源 | 一组 H20×8；保留弹性保活和其他业务 |
| LoRA | rank128 / alpha256，dropout0，all-linear，与旧两组相同目标范围 |
| 训练数据 | 同一份20,120行、source-only，原答案不修改，新候选不混入 |
| Epoch / 更新 | 2轮，global batch8，共5030步；额外保存2515和5030步 |
| 学习率 | 5e-5，cosine，warmup3%，其余沿用基线 |
| 输入预算 | 8192训练token，图像262144pixels，thinking off |
| Checkpoint | 每500步及epoch末保存模型、optimizer、scheduler和RNG；全部保留 |

r64-step500的早期编辑结果优于r16-step1500，是值得继续测试容量的信号；步数不同，不能据此认定单独提高rank一定改善质量。r128在继续增大容量的同时降低峰值学习率，避免延长训练时更新过大。该主实验为LoRA，不称为全量微调。

## 启动和验收

当前两个固定checkpoint的500题生成与评分全部完成后，读取原GPU节点状态。H20八卡每卡至少80GiB可用，才在同一节点依次运行：训练数据smoke64的8步探测、checkpoint4恢复到step8、随后从原始预训练权重开始5030步主实验。探测阶段与主实验单独记录，不加入论文主结果。

探测须验证实际r128/alpha256、语言/视觉/aligner的adapter可训练、未意外解冻底座；loss有限；模型与optimizer/RNG checkpoint齐全；恢复后从step5继续。任何缺证或失败都不自动宣告主实验启动。

主实验每个完整checkpoint生成独立ready marker。随后分配到既有H20或A800评测节点，每节点只保留一个vLLM generator，其他业务不停止。每个模型在五套固定benchmark上保留单次greedy、8192输出token、16384context、262144pixels和相同严格判分。模型间不复用生成结果。

所有checkpoint的逐benchmark结果保留在网页表格。共享雷达显示最新主实验checkpoint及epoch结果，未完成轴留空，完整100题的轴才显示成功率。主结果预先指定两轮终点，较早checkpoint用于训练趋势对照。

## vLLM速度

现有两个generator的eager配置和已完成回复保持完整。先在训练专用64例、每批32例上验证本机原生Qwen4 breakable CUDA Graph，输出预算仍为8192、单次调用，不加入benchmark成绩。只有真实运行完成、输入ID一致、图配置有效后，后续checkpoint采用图模式及32例批量。记录实际生成吞吐与初始化耗时，不用缩短输出预算制造加速结论。

单进程`LLM(data_parallel_size>1)`在当前版本被显式拒绝；数据并行须走官方多进程/外部启动接口，不能直接把该参数塞到现有单进程代码。

连续批处理对照使用同一模型与同一64例、相同32并发上限和全部输入/输出预算。通过公开`LLM.enqueue`排入队列，由`llm_engine.step`逐请求收取完成结果并即时落盘，不等待固定批次中最慢的题。逐请求校验native输入token和case绑定，保留输出差异计数；同硬件对照确实更快后才将该模式用于后续checkpoint。旧正式500题不复调。

A800共享节点的初始化显存预留为0.60，H20为0.75，两者KV均为8GiB/卡。新训练输出、运行缓存和主实验合并权重存LF5，共享PLE缓存避免每个阶段重复约38GiB；原底座、源checkpoint与全部评测回复保留。

后续checkpoint复用对应H20/A800图模式验证的编译与kernel缓存；每个checkpoint的原始回复、评分和生命周期仍独立。IPC按PID独立创建。固定硬件的相同架构不再为每个step新建空的Triton/CUDA缓存，减轻重复冷启动；实际收益以各次`ready_at`与生命周期开始时间核验。

FSDP2 checkpoint没有普通`adapter_config.json`，Swift泛用恢复会构造空`SwiftModel`并在Accelerate加载时触发`assign`接口错误。固定代码通过Swift的`model_prepare_hooks`重建原PEFT结构，并核对保存的rank、alpha、参数范围与checkpoint元数据；模型、优化器、scheduler和RNG仍交由原生Accelerate恢复。4→8步恢复实测通过后才开始主实验。

## 数据与网页

CPU teacher数据生产持续运行，追加候选单独积累，最终审核前不进入这次冻结训练集。训练网页保留原始loss淡线，同时显示100步移动均值、最后100步与前100步的均值差。构造、生成、执行、评分、主实验训练分别显示真实状态。
