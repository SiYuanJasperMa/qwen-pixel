# RadarBench-500 v1

This is an outcome-independent screening experiment to identify the editing
domains in which code-producing language models are competitive. It is not a
full-test-set SOTA claim.

The three methods are GPT-6.1-Sol, the fixed Qwen4-35B-A3B pretrained checkpoint,
and Qwen-Image-2.1. Each method receives the same source RGB bytes and original
instruction and produces exactly one output per case. Coding methods use the
same source-only program contract and declared 8192-token output cap. Model-native
multimodal layouts/preprocessing are recorded. Qwen4 uses greedy decoding, and
the hosted GPT reference uses its existing high-reasoning interface. Qwen-Image
uses its pinned checkpoint, 40 steps and seed 42. The older EditVal-200 6144-token
protocol is preserved as a separate experiment.

The five initial axes are MagicBrush official first-turn test cases, Emu Edit official
test, PIE-Bench++, GEdit-Bench official English cases, and ImgEdit-Bench single-turn.
Each contributes 100 cases. ChartSync is an optional later supplement, currently
blocked by source-image CDN timeouts; it is not part of this frozen 500-case cohort.
A fixed hash chooses cases within
pre-existing official task types, with equal type coverage capped by actual
category availability. No model output is consulted during selection. Missing
selected assets are repaired, not replaced by different cases. All benchmark
images and instructions remain evaluation-only.

Historical outputs are reused only after matching source bytes, instruction,
model and generation settings. Unverifiable/different actor protocols remain
separate; notably old ImgEdit GPT generations used an additional actor rubric.
The original raw outputs and scores are preserved. New calls and judge calls
have start markers and are not replayed automatically after an unknown outcome.

The radar axis is strict editing success: instruction adherence, unrelated
content preservation, visual quality and complete visible target extent must
all score at least 4/5, and target_extent_complete must be true. The common
two-image judge is GPT-5.6-Sol with the frozen 2048-token low-reasoning rubric.
Raw scores/pass remain available. A complete program response with no executable
valid image is a method failure and remains in the denominator. Service or
unknown outcomes stay pending. Only completed five-axis model series are drawn;
missing rates are never filled with zero.

The presentation also shows each completed individual axis for incomplete methods
as unconnected points, explicitly labeled incomplete. These are never connected
into a complete polygon. Pairwise comparisons between any two completed methods
are available without waiting for the third method. Exact McNemar p-values are
exploratory and unadjusted; repeated source images are additionally handled with
paired source-cluster bootstrap intervals. No small category result establishes SOTA.

MagicBrush reference RGB MAE, RMSE and PSNR are auxiliary deterministic diagnostics
with explicit output coverage. Whole-frame unchanged-pixel fraction is descriptive,
not a score of preserving the correct unedited region; a no-op can maximize it.
Target images remain private evaluator inputs and never enter actor observations.

The report includes exact denominators, output availability, method failures,
per-official-type outcomes and exploratory paired tests. The category-balanced
screening result is distinguished from official natural-distribution scores.
Any later SOTA claim must specify the official task/track and include complete
coverage, official metrics and the strongest accessible contemporary baselines.

The experiment uses cloud storage. Target images and source plotting code are
not included in model observations. ChartSync references are stored separately
from actor tasks. RL and previous SFT remain paused. Qwen4 four-GPU inference
requires explicit resolution of the previous eight-idle-GPU constraint and a
fresh Job/Trial/Pod/GPU verification. Native image generation also requires a
fresh verification of its designated GPU.
