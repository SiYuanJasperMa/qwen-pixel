# 持续目标：完成 Qwen Pixel-Edit 训练与实验主线

用户于本轮明确要求持续监控、持续推进至完成，不需反复提示。

## 目标

取得可复核的 SFT loss 与编辑质量学习曲线，判断训练曝光是否充分；验证 RL 是否在相同 SFT 起点上带来额外收益；在同一协议下与 GPT-6.1-Sol、Qwen-Image 和原生 Qwen 比较。持续更新网页与实验方案，直到下列验收项全部闭合。

## 完成标准

1. EditVal-200 冻结完成：100 MagicBrush 官方 dev + 100 Emu 官方 validation，原始英文指令、source bytes、任务 IDs 和哈希可核验；训练与最终 test 隔离。选样不是按模型成绩筛选。
2. GPT-6.1-Sol、Qwen-Image、原生 Qwen 9B/27B、已保留 SFT adapter 在同一200题完成评测和评分，逐项报告服务失败、解析/执行失败、评分待完成、成功与完整分母。
3. 全部最终合格历史与新增 RFT/TI 数据形成冻结训练版本，原始数据保留。运行较充分 SFT，保存约0.25/0.5/1/2轮曝光 checkpoint，取得loss和同一EditVal质量曲线；依据验证结果决定是否进一步延长，不用8M tokens冒充一轮。
4. 从验证选出的SFT起点进行RL：先50次真实optimizer更新，0/10/25/50节点评测，并与continued-SFT对照。根据效果延长至100/200或定位未有效的原因，复核主结论稳定性。既有3步smoke不算正式RL证据；失败或无提升仍须如实形成结论。
5. 完成MagicBrush、Emu Edit、PIE-Bench++、GEdit-Bench、ImgEdit-Bench正式测试上的主模型对比，补齐需要的官方指标、协议说明与源图分组的不确定性分析。不把自建judge分数冒充官方数字。
6. 本次真实结果写入网页和方案，并实际回读： https://huggingfriends-qwen-pixel-live.static.hf.space/index.html 。主区只展示SFT趋势、baseline差距、RL收益；配比/RGB等历史探索保留在归档。

## 每轮执行

- 读取本文件、CORE_TRAINING_PLAN_20261130.md及最新运行回执；随后执行本轮真实状态/日志/产物检查，历史说明不算实时证据。
- 有失败就依据直接日志定位并修复已授权的工作；确认旧进程已退出、保存已有回答后再恢复，不能盲目重交或重复生成完成答案。下载、排队和等待评分期间继续完成其他独立工作。
- 推进当前可执行的下一阶段，不把持续工作降为只有状态汇报。必要的训练代码更改先验证、Git分支commit/push并固定版本；遵守merlin-job的当前配置、资源、预检与回读要求。
- 核验模型实际加载、真实train step/optimizer update、checkpoint、图像输出和评分。启动/运行回执不等于业务完成。缺少证据就标未知，不能填0或声称已完成。
- 每轮给用户简短更新；有完整阶段结果时汇总真实计数和结论。所有验收项完成后停止该巡检，不留下重复定时任务。

## 当前执行锚点

云盘工作区：`/mnt/bn/embodied-lf3/masiyuan/qwen_pixel`。

- H20验证/训练候选：control-plane `cn`，Job `311e73228b27bad7`。历史本轮查得Trial `461880460`、Pod `trial-461880460-trialrun-461880460-worker-0`；每次监控须重新从当前Job响应确认，不照搬旧Pod SID。
- 正式benchmark现有GPU队列：control-plane `cn`，Job `512bdb4d628fd0aa`。保留现有工作，不干扰其他GPU进程。
- 验证准备主回执：`benchmarks/five_suite_20261128/runs/editval200_preparation_v1.json`。v2等待器已因旧下载进程仍运行而超时，不能把v2失败当成v1主下载失败。官方Emu两份parquet仍在下载，必须校验完整官方SHA-256。
- GPT61参考：`runs/editval_gpt61_reference_v1.json`。
- H20评测：`runs/editval200_qwen27_h20_v1.json`、`runs/editval200_qwen9_h20_v1.json`、`runs/editval200_sft27_h20_v1.json`、`runs/editval200_qwenimage_h20_v1.json`。这些进程当前等待完整验证输入，尚无新分数。
- Qwen-Image评分：`runs/editval200_image_scoring_v2.json`，等待窗口24小时；v1评分器在开始评分前已停止，退出码-15为本轮主动停止，不是模型失败。
- 上述相对runs路径都位于`benchmarks/five_suite_20261128/`。
- 长SFT和50步正式RL尚未启动，不得写为已启动。RL已增加`--save-at-updates 10,25,50`及真实更新/KL/clip/长度记录，尚需实际训练验证。
- 本轮代码分支：`study/editval-learning-curves-20261130`；远端已核实commit `9c1c719910beffc0b54e8568ee425335f6b78d76`。之后改动需另行固定commit。

## 约束

数据、模型、缓存和结果使用云盘；复用已有权重，省用embodied-lf3。保留历史数据、回答和checkpoint。InstructPix2Pix不新增。当前主线纯英文、单源图，评测每题一次completion，无repair/best-of-K；RL训练允许多个真实rollout。最终训练使用全部合格存量与新增数据，不能把新增约1k目录当全部库存。其他模型规模按实际显存可用性开展，不干扰已有任务。用户授权持续监控与推进，不授权绕过skill的具体写入门禁。

## 平台goal状态

原生create_goal已实际调用，但平台返回：`cannot create a new goal because this thread has an unfinished goal; complete the existing goal first`。旧goal仍为blocked，旧目标尚未被实际证明完成，因此不虚报complete。本文件是本轮持续工作目标，持久cron负责自动续接；不宣称原生新goal创建成功。

持久巡检ID：`3d5fc21e`，约每15分钟触发，首个工具回执时间为`2026-11-30T20:23:47+08:00`；会话繁忙时实际执行可能延后。平台单个循环7天自动到期，未完成时按本轮持续授权续接，并先检查避免重复。全部验收通过后删除该巡检。

## 最新推进与后续动作

- 用户已表示清理旧goal并明确授权创建新的原生goal。本轮create_goal再次实际调用仍报unfinished；get_goal仍返回旧blocked目标。下一轮先实际检查平台goal，若已为空即创建本文件定义的新目标，不能把旧目标虚报complete来绕过。
- EditVal准备v3已成功完成，200题SHA为`a03c2a5ab4eb8b7adf5c296ddc2bd81c6214dc39be2a1380d553dd0a8604e85a`。官方Emu validation文件里的行split是dev，不是混入训练。GEdit输入已完整606题；官方en标签指令中的非英文引用文本保留。
- SFT旧adapter已原字节复制到`benchmarks/five_suite_20261128/training_assets/adapters/mixed_checkpoint1343`，8文件共338852664字节，hash一致，worker可读。旧SFT评测v1主动停止（-15），v2因输出身份路径改变失败；旧空尝试完整移入`runs/editval200_v1/Qwen-Pixel-SFT-27B-original-path-attempt`，确认没有已生成回答。当前运行是`runs/editval200_sft27_h20_v3.json`，模型已MODEL_READY且开始产生回答。
- 原生Qwen9、Qwen27均有MODEL_READY与真实回答；Qwen-Image有真实生成结果。当前评分有旧GPT-5.5 Modelhub下线错误和480/500尺寸不齐，不能把待评分当模型失败。
- 新评分候选仅处理原有输出，不生成editing答案。`paper_judge_canary_v2`的GPT62三图高预算canary观察超过20分钟无分数，已主动停止，退出原因是观察预算，不证明provider故障。GPT56三图canary`paper_judge56_canary_v1`仍需检查；更简洁两图low-budget候选`paper_judge_two_image_canary_v3`仍需实际验证。后续最多做有新依据的依赖诊断，不能无界加canary。
- `runs/editval_paper_scoring_v3.json`已创建，需`runs/paper_judge_two_image_canary_v3/passed.json`实际存在才开始统一补分；out为`runs/paper_scores_v3`。通过后补齐同200题且统一judge版本，再扩展formal；旧分数和输出保留。不成功就如实保留评分阻塞并修复真实原因。
- `runs/sft_curve_data_audit_v1.json`正在处理23789行当前可追溯质量输入；`sft_curve_data_v1/status.json`和log记录真实进度。完整五套test保护已输入。审查完成且manifest.final_frozen=true后才启动长SFT；原图按原字节stage，不能缩图沿用旧坐标。
- 新trainer支持--save-at-steps与真实曝光记录；按最终N行和accum2设置两轮horizon=N步、0.25/0.5/1/2轮checkpoint（ceil(N/8),ceil(N/4),ceil(N/2),N），完整continuation state保留。启动前核验空闲GPU（已有0..3推理，不抢同卡），固定代码commit与参数、实际加载/step/ckpt；当前长SFT和50步RL仍未启动。

最新：两图、low reasoning的GPT-5.6-Sol judge canary v3已经通过（no_op拒绝，480→500原生输出已评分），统一补分`editval_paper_scoring_v3`已经开始，结果在`paper_scores_v3`，同一协议不能混旧Gpt55成绩。当前这个scorer实例在修改失败计数代码之前加载，仍把无输出项记录为output_unavailable；需在保留所有完成分数并处理inflight后恢复到最新版本，或独立核验完成响应的解析/执行失败以形成完整200题分母，不能让真实method failure永远变成待评分，也不能将无完成响应的4055/服务故障当模型失败。先检查identity.json里的script hash与当前文件，改变协议/模型时另开版本。

数据审核v1为增加并行与保留错误证据而主动停止（-15），旧完整行和eligible行均保留。当前为`sft_curve_data_audit_v2.json`，16workers、--resume、每线程独立processor；冻结输入仍是23789行，已审查行保持原id/index。失败的同代码执行最多重试一次，成功的两个RGB结果必须逐字节一致，未生成新的teacher回答。一条v1执行失败经直接复跑成功，原因尚未确认；不能把所有该类条目直接判坏标签。v2记录实际execution_failures，待查看。审核完成前仍不启动长SFT。

最新reference已闭合：GPT61为44/200=22.0%，197张有效图像已评分、3个有完整响应证据的代码错误失败；唯一无完整回答的InvalidChunkLength传输缺项经同payload恢复，原错误保留且未重生成其他答案。Qwen-Image为137/200=68.5%。使用`paper_scores_v3/reconciled_summary.json`，不要让旧scorer的output_unavailable字段把代码错误永久当未评分。

`reconcile_editval_scores.py`独立依据已有完成响应/执行证据关闭分母，服务未答、资源错误保持pending，不虚构图像质量分。当前回执`editval_score_reconciliation_v1.json`；checkpoint新模型的分数读`paper_checkpoint_scores_v3`。后续还需调查原生Qwen的execution_pending，不能把未核实执行故障归为模型语义错误。

自动长SFT入口`start_core_sft.py`已实现数据冻结/hash、固定代码commit和空闲GPU门禁；目标GPU4，checkpoint GPU5。两轮planned horizon=N行对应N optimizer steps（accum2），checkpoint精确ceil(N/8),ceil(N/4),ceil(N/2),N。hook为`eval_core_checkpoint.py`，在独立卡输出完整EditVal-200，generation-only避免旧Azure judge阻塞推理；CPU侧统一judge另进程。当前需固定新代码commit、创建detached工作树、提交这条等待冻结入口；没有真实train step前仍不能说训练开始。
