# 正式 image-editing 实验方案（2026-11-28）

当前正式组合：MagicBrush、Emu Edit、PIE-Bench++、原版 GEdit-Bench 英文、ImgEdit-Bench。
此前两套主评测的决定已被本轮用户指定的五套组合替代；旧文档保存在 benchmarks/five_suite_20261128/benchmark_plan_previous_two_suite.md。

## 执行顺序

1. Qwen-Image-2.1 原生 image-editing 基线：复用已校验的现有权重，官方 QwenImage21Pipeline，40 steps，seed 42，每题一张图。先在已准备的 737 条 ImgEdit 输入上验证并批量生成；H20 0/1 分片不重叠。
2. GPT-6.1-Sol、GPT-6.2-Sol、DeepSeek-V4.1-Flash、GLM-5.4 用相同 source RGB、原始英文指令和单次程序输出协议评测，作为论文训练前的能力证据。API 身份、时间、可获得的实际版本与 token 用量记录到结果；未知字段不猜。
3. 原生 Qwen 9B/27B 与训练后 Qwen 分列。实际模型 ID、checkpoint revision、Base/后训练阶段必须明示；不用目录名冒充公开模型身份，也不将不同训练阶段的差异直接归因于参数量。
4. 旧数据继续保留、筛选和复用。最终 SFT 使用全部最终合格的 RFT/TI 数据，在 EditVal-200 上选择训练时长；不再新增配比扫描。SFT 后的真实图像 outcome RL 和 continued-SFT 对照仍属于主线，实际 token/计算消耗分别记录。

## 五套口径

| Benchmark | 所选范围 | 主要证据 | 当前接入状态 |
| --- | --- | --- | --- |
| MagicBrush | 官方 test；mask-free single-turn；multi-turn 单列 | 经典人工标注、参考目标与编辑保留 | HF 官方元数据核验：1,053 turns / 535 sessions；图像待接入 |
| Emu Edit | 官方 test，validation 独立保留 | 多类基础编辑与原图保持 | HF 官方元数据核验：test 3,589；不能误用 validation 2,022 |
| PIE-Bench++ | 官方完整 release；固定原始 caption/action 文字适配 | 单轮联合编辑与原图保持，mask 仅用于评估；官方指标待计算 | 十个官方 shard 已验 checksum；700 原图与任务已准备，535题包含多项编辑 |
| GEdit-Bench | 原版完整英文设置，不替换成 v2 | 官方语义/感知/整体评分 | 原版 HF revision 已核查，实际题数与 evaluator 待闭合 |
| ImgEdit-Bench | 固定版本完整 single-turn；dedicated multi-turn 单列 | 综合编辑、复杂指令与累计编辑 | 737 cases / 167 source groups 已逐图验证；当前 GPT-5.5 scorer 是 adapted |

主单轮条件为 source image 与英文编辑条件；MagicBrush、Emu、GEdit、ImgEdit 使用原始指令。PIE-Bench++ 没有原生自由文本 instruction，使用固定的官方 caption/action 文字适配。目标图和 mask 不提供给部署模型。
MagicBrush 单轮每个 turn 用官方 source（后续 turn 的官方 source 是已编辑的中间图）；这不等于 end-to-end multi-turn。
真正多轮使用模型上一步输出作为下一步 source，每轮一次 completion，不在失败后用 ground truth 重置；累计错误、缺失与失败单列，不能把官方中间图单轮分数当累计多轮分数。
PIE-Bench++ 的 source/target captions、edit_action 与 aspect_mapping 原文作为共同文本条件，所有方法相同，mask 仅评分使用；这是 adapted setting。改进版更改了编辑标注，保留了原版原图，不与原 PIE 的分数直接对比，两者同源图都禁止进入训练。
各 benchmark 原生量纲分别报告，替代 evaluator 必须标注 adapted，不直接与论文抄录数字比较。不能以保存原图的高保留分替代编辑完成。

## 训练隔离与存量复用

仅官方 train split 可以进入候选任务池，test 与开发调参集合均不做 SFT/RL 正样本。
评测保护按 source/session family、实际 RGB、目标图、中间图、裁剪版本、ID 和近重复执行，不只检查文件名。
本轮旧 MagicBrush 快照的 1,053 条监督行均记录为 train、共 705 task IDs；这只是元数据核查，不是官方 ID 对齐或 RGB 去污已通过。
全部最终合格旧任务与新增监督进入统一训练池。新候选先通过完整代码/执行/复跑/非 no-op/四项图像质量，再补 source-grounding、五套去污及 native processor budget，才进入最终训练冻结集。
存量按整体项目管理，不因新增构造目录或审核规则变化而重置。早期 8,601 行 RFT 对照属于 12,006 行混合对照的重复导出；另有 22,768 行旧质量筛选快照及本轮新增候选。2026-11-30 已建立统一候选索引与新版初筛标注，保存于 `benchmarks/five_suite_20261128/retained_inventory_v1/`，原始 JSONL 不覆盖、不删除。按相同 source 路径、system、instruction、answer 与 RFT/TI mode 去重后的审计快照为 35,763 行，其中 32,796 行通过英文/代码契约/图片路径初筛，2,967 行标记复核；这不是最终论文训练集规模，RGB/近重复去污及其余最终审查仍待完成。初筛标记包含旧代码版本兼容写法，不能直接当作图像质量失败，应规范化或复核后复跑。
新增采集以公开任务分类和独立 dev 为依据；不把 test 失败 case 改写成训练题，不用 test 成绩选择 reward、配比或 checkpoint。

## 存储与证据

新增资产、代码、模型 metadata、结果和运行日志均写 embodied-lf3 项目下；已有权重通过只读链接复用，不再下载或复制整个模型集合。
统一运行目录为 benchmarks/five_suite_20261128；机器配置见 five_suite_registry.json，旧 MagicBrush 审计见 magicbrush_legacy_split_audit.json。
此方案不等于五套全部已跑完。模型加载 marker、实际输出图片、计数、exit code 和 evaluator 回执分别验收。


本轮收敛方案见 CORE_TRAINING_PLAN_20261130.md：主实验为 SFT loss/质量学习曲线、EditVal-200 上 GPT-6.1-Sol 与 Qwen-Image reference、SFT→RL 对比 continued-SFT。PIE-Bench++ 使用固定官方字幕与 edit_action/aspect_mapping 文字适配，700题；不与原 PIE 结果直接混报。
