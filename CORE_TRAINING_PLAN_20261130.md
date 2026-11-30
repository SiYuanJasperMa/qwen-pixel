# Qwen Pixel-Edit：收敛后的训练与实验方案

本阶段只回答三个问题：SFT 的 loss 与编辑质量如何随训练量变化；RL 能否在同一 SFT 起点上进一步提高质量；学生与 GPT-6.1-Sol、Qwen-Image 的差距有多大。旧配比、RGB 与推理数值探索保留为归档，不再作为主实验矩阵。

## 统一验证与基线

- EditVal-200：100 个 MagicBrush 官方 dev 任务、100 个 Emu Edit 官方 validation 任务；MagicBrush 按 session 去重并排除旧 eval64 的 session，Emu 按官方任务类型平衡抽样并按原图 hash 去重。固定 seed、case IDs、source bytes 和 manifest SHA-256。
- 使用官方原始英文指令，保留完整 RGB 原图尺寸；不输入目标、mask 或官方目标描述。程序模型统一 source-first、同一 system/prompt、6144 输出 token 上限和单次 completion；本地模型使用 deterministic greedy。API 的 reasoning 与内部图像预处理不可视为与本地模型完全等预算，必须保留服务回执。
- 首轮测 GPT-6.1-Sol、原生 Qwen 9B / 27B、已保留的混合 SFT 27B adapter、Qwen-Image-2.1（40 diffusion steps、seed 42、一张输出）。完整训练后检查点使用同一协议。
- 验证集使用相同四维图像结果 judge：指令遵循、非目标保持、视觉质量、完整目标区域，各项至少 4/5 且区域完整才算严格成功。服务失败、截断、执行失败、评分待完成分别记录。部分已评分子集不作最终排名。
- EditVal 用于选训练时长和 RL 超参数，严禁用于 SFT/RL 或 teacher 训练数据生成。五套正式 test：MagicBrush、Emu Edit、PIE-Bench++、GEdit-Bench、ImgEdit-Bench；保留原来完整 test 分母，最终补齐各 benchmark 官方指标。++ 不与原 PIE 的分数直接混报。

## SFT：训练量与质量曲线

训练数据是全部最终合格的历史存量加新增 RFT/TI 监督轨迹，去重后冻结；不把新增约一千候选当成整个数据集。RFT/TI 按监督行计数可相加，同时单报唯一 source/task 数。InstructPix2Pix 停止新增，历史数据保留；不符合最终来源或质量要求的监督不进入本次训练。

最终筛选需实际完成：英文与执行契约、完整代码及图像审核证据、正式 test 和 EditVal 原图/同源图排除、精确 Qwen processor 的上下文和输出预算检查。按真实原图训练，不能缩图后沿用绝对坐标标签。原数据保留，筛选和排除理由另存。训练前冻结 manifest 和哈希，之后新增数据进入下一版本。

固定主配方：assistant-only SFT，LoRA rank 16 / alpha 32，language-model hybrid scope，无额外 geometry 权重，bf16，SDPA，gradient checkpointing，context 8192、image_max_pixels 262144、accumulation 2、初始 LR 2e-5。先计划两轮合格数据曝光，warmup 取总步数约 3%；scheduler 的跨度按完整两轮设置，不再以 8M token 提前衰减完毕。先以 27B 验证主配方，9B 使用相同数据与同模型内前后对照；不能把不同代际差异当作纯参数量效应。

在 0.25 / 0.5 / 1 / 2 轮附近保存 adapter，记录实际 sample IDs、唯一覆盖、累计优化样本数、跳过及 assistant tokens。保留完整 optimizer/scheduler/RNG/sampler continuation state。各检查点测完整 EditVal-200；若 1→2 轮质量仍提高且无保持能力退化，再扩至 3 轮。固定计划 horizon 后中途采样 checkpoint；不因想早点观察而缩短 scheduler。

当前历史混合 seed42：1343 optimizer steps × accumulation2 ≈2686 次优化样本，相对于12006行约0.224名义轮次；seed43同预算同样不构成一轮。历史缺少完整采样日志，不能反推精确唯一覆盖。尾段 seed42 最后100步 loss略降、seed43上升，不支持“最后还一直明显降低”。旧中间 checkpoint 不在磁盘，seed43只有曲线没有adapter；不能补造。已有seed42最终adapter可以重新评测。旧adapter重启不称完整状态续训。

图表：训练 loss 对 actual assistant tokens / 实际曝光；EditVal 严格成功率与各质量维度对曝光。GPT61和Qwen-Image是同验证集固定水平 reference；只在完成同一200题评分后绘制。按源图分组 bootstrap 区间，并比较相同 case 上的成功变化。

## RL：是否在 SFT 上增加收益

旧 RL 两次各3个真实更新只算工程smoke；固定数值复测 SFT11/64→RL10/64，未显示稳定改善。不把旧greedy的3→11提升作为正式收益。

起点由 SFT 的 EditVal 曲线选定。使用与验证/测试分离的训练任务，冻结起始 SFT reference，单轮程序 completion，每组4个真实采样。执行实际程序并评估实际图像；执行或语法成功本身不给编辑成功奖励。现有奖励最高1，合格的部分结果较低，零方差组跳过；judge缺失不可当作零奖励。

先跑50次**真实optimizer更新**，在0 / 10 / 25 / 50更新保存并测同一EditVal；rollout group上限与更新目标分开，例如最多400组。初始设置LR1e-6、beta0.01、temperature0.7、top_p1、group4、输出6144、context8192。每个节点记录真实更新、rollout数、各质量维度和奖励分布、零方差/评分缺失跳过率、KL、输出长度、成本和耗时。只有效果改善且无显著保持/质量退化再延长100/200更新；若大量零方差或解析/截断失败，先定位瓶颈，不能靠增加无效组宣称训练更充分。

同一SFT起点同时做continued-SFT控制。按实际assistant训练token及耗时报告匹配程度，RL采样、judge成本单列，不能把“同optimizer步数”直接称同计算预算。50步阶段确认后用第二seed复核主收益；主表只保留最佳SFT、SFT→RL、continued-SFT和baseline。RL优化目标与最终验证judge有共同来源，最终test须包含官方指标以及盲评样例复核，避免只学会迎合自建judge。

执行支持：`rl/run_oneshot_grpo.py` 新增 `--save-at-updates 10,25,50`，按实际成功的 optimizer 更新保存检查点，并逐组记录累计更新、rollout、KL、clip比例和输出长度；支持 `--checkpoint-hook` 将每个检查点交给同一 EditVal evaluator。checkpoint 是可评测的 policy adapter，不包含完整 RL optimizer/RNG 状态，不能声称可精确断点续训。此次尚未启动50步正式RL，需先由SFT质量曲线选定起点。

## 执行与收口

已有8×H20任务311e73228b27bad7本轮实测GPU均为空闲；现有A800任务继续正式benchmark。优先占用H20进行EditVal和checkpoint测量，训练与评测不抢同一卡。结果与缓存均放云盘；不复制大模型权重，检查引用路径真实可达。代码版本、模型/adapter哈希和运行配置必须记录，启动回执不等于模型加载或评测完成。

网页只主展示SFT学习曲线、EditVal baseline/学生比较、RL增益验证；旧配比/RGB/旧64题表格收进折叠归档。没有完成的测量显示待测，不画假参考线。

## 本轮执行补充（2026-11-30）

EditVal-200 已冻结，task SHA-256 为`a03c2a5ab4eb8b7adf5c296ddc2bd81c6214dc39be2a1380d553dd0a8604e85a`。Emu官方validation两份文件共2022行，原生行split标记是`dev`，保留该原生字段并依据经过SHA校验的validation shard身份选取100行。GEdit官方英文tag范围606题、604 source groups、9 shards均已准备；英文指令里的其他语言引用文字按原文保留，不能被字符启发式排除。

已有输出的评分发现两类真实基础设施/协议阻塞：GPT-5.5旧Modelhub接口部分请求返回下线错误；Qwen-Image原生网格可产生480×480，而source为500×500，旧差分检查直接拒绝不同尺寸。原始输出和旧分数保留。新增评分适配在source RGB画布上用Lanczos对齐输出、记录native尺寸与alignment；judge替代路线先做真实no-op与尺寸差异canary，验证成功后在独立版本统一补评分，不与旧judge混合排名。GPT-5.6-Sol只作为待验证judge候选，不新增到四个editing teacher baseline中。

长SFT数据审核输入为22768行已质量筛选的旧快照与本轮冻结读取的1021行新增候选，共23789行；其他早期原始数据仍保留并待质量复核，不算被删除。`prepare_sft_curve_data.py` 正在检查完整五套test、全MagicBrush dev、全Emu validation及EditVal保护，执行精确27B processor预算、规范共同prompt、确定性双复跑、source画布与原图保持，再按原始字节stage到worker可见的云盘。最终行数以实际审核结果为准，未完成不能称最终合格或已训练。

SFT trainer新增显式`--save-at-steps`，并记录累计优化样本次数、数据曝光与唯一sample IDs，完整恢复时从逐step日志重建覆盖；trainer源文件hash绑定continuation identity。训练仍待数据冻结，当前只有原生/旧adapter验证推理开始，长SFT与正式50步RL未启动。

两图low reasoning的GPT-5.6-Sol judge在真实canary中拒绝no-op且完成尺寸差异评分，已开始EditVal独立v3补分。该版本统一judge并保留原生图像，先完成200题的实测；仍需官方指标和盲评复核支撑最终论文质量结论。SFT审核已由4workers恢复为16workers，每线程独立processor，保留已完成工作和完整行备份；失败执行只对同一程序作一次重试，不在成功图像中挑选。最终两次成功RGB必须完全一致。

EditVal reference已闭合：GPT-6.1-Sol source-only程序为44/200=22.0%，Qwen-Image为137/200=68.5%。前三个缺项是有完成响应证据的语法/库调用错误，按协议失败；唯一传输缺项仅恢复未收到的完整答案，其他答案未修复。这是自建四维judge下的结果，不是官方benchmark分数；不能据此宣称程序teacher达到专用编辑模型整体水平。后续重点仍为训练是否改善、接近source-only teacher，以及各编辑类别的实测差距。

长SFT自动入口等待完整审核manifest，校验数据hash与固定commit后才用独立GPU4启动；checkpoint hook在GPU5生成完整EditVal-200，统一图像评分在CPU/API进程完成。没有数据冻结和实际train step证据时只报告等待，不把已提交入口称已训练。已验证未冻结/被更改数据均不会启动trainer。
