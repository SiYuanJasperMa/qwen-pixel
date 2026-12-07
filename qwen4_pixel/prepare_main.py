"""Validate and freeze the authorized r128/two-epoch manifest without using GPUs."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import re
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import sha, write

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
SFT = RUNS / 'qwen4_standard_sft_20261207'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    a = p.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', a.code_commit):
        raise ValueError('A fixed forty-character code commit is required')
    if a.output.exists():
        raise ValueError('Refusing to overwrite an already frozen main manifest')
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HOME=str(SFT / 'runtime/primary_cpu_validation/hf'), HF_HUB_DISABLE_XET='1')
    from swift.arguments import SftArguments
    from swift.callbacks import callbacks_map
    import torch
    import qwen4_pixel.sft_main_callbacks  # register the committed callback
    recipe = json.loads((CODE / 'configs/qwen4_standard/lora_fsdp2_r128_e2.json').read_text())
    known = {f.name for f in dataclasses.fields(SftArguments)}
    unknown = set(recipe) - known
    if unknown or 'qwen_pixel_main' not in callbacks_map:
        raise ValueError('Framework does not expose the recipe fields/callback: ' + str(unknown))
    if torch.cuda.is_initialized():
        raise ValueError('CPU preparation initialized CUDA')
    data = json.loads((SFT / 'data/manifest.json').read_text())
    train = data['splits']['train']
    probe = data['splits']['smoke64']
    if train['rows'] != 20120 or sha(train['file']) != train['sha256'] or sha(probe['file']) != probe['sha256']:
        raise ValueError('Frozen training data changed')
    if not data['source_only'] or data['answers_changed']:
        raise ValueError('Main training must preserve the source-only baseline data')
    model = RUNS / 'qwen4_models/Qwen4-35B-A3B-849378c8'
    snapshot = json.loads((model / 'model_snapshot_complete.json').read_text())
    if snapshot['revision'] != '849378c8db0d4537b7c6731738147378729d8920':
        raise ValueError('Pretrained model revision changed')
    manifest = {'created_at': time.time(), 'status': 'configured_waiting_for_existing_eval',
                'authorization': 'user: larger LoRA, two epochs, after current evaluation; CPU data production continues',
                'rank': 128, 'alpha': 256, 'epochs': 2, 'expected_steps': 5030,
                'global_batch_size': 8, 'steps_per_epoch': 2515, 'learning_rate': 5e-5,
                'save_steps': 500, 'extra_epoch_checkpoint_steps': [2515, 5030],
                'checkpoint_retention': 'keep all original adapters, optimizer/RNG states and evaluation outputs',
                'model_id': snapshot['model_id'], 'model_revision': snapshot['revision'],
                'model_directory': str(model), 'training_file': train['file'],
                'training_data_sha256': train['sha256'], 'source_training_data_sha256': data['source_sha256'],
                'rows': train['rows'], 'source_only': True, 'new_candidates_added_to_this_run': False,
                'probe_file': probe['file'], 'probe_sha256': probe['sha256'],
                'framework': 'ms-swift FSDP2', 'swift_commit': '6ea06bafd7fd924ca10500e7f231b34613d436cc',
                'code_commit': a.code_commit, 'run': 'lora_r128_e2',
                'marker_directory': str(SFT / 'main_checkpoint_markers'),
                'baseline_models': ['Qwen4-LoRA-r16-step1500', 'Qwen4-LoRA-r64-step500'],
                'benchmark_tasks_sha256': sha(RUNS / 'radar_bench500_v1/inputs/tasks.jsonl'),
                'training_job': ['fc8ed97811f9ece9', '466335384', 'trial-466335384-trialrun-466335384-worker-0'],
                'evaluation_jobs': [['3511c384488c61d3', '466335342', 'trial-466335342-trialrun-466335342-worker-0'],
                                    ['f36659edcf51abf3', '466814373', 'trial-466814373-trialrun-466814373-worker-0']],
                'training_gpu_policy': 'H20x8 after both baseline evaluations finish; preserve elastic keepalive',
                'evaluation_gpu_policy': 'one vLLM generator per job; require >=24GiB free per GPU',
                'selection_policy': 'predeclared final two-epoch checkpoint; all intermediate results retained',
                'native_gpu_validation': 'pending 8-step probe and checkpoint-4 resume before the main run',
                'cpu_validation': {'recipe_fields_checked': True, 'callback_registered': True,
                                   'cuda_initialized': False, 'train_sha_checked': True}}
    write(a.output, manifest)
    assert json.loads(a.output.read_text()) == manifest
    print(json.dumps({'manifest': str(a.output), 'rank': 128, 'epochs': 2, 'expected_steps': 5030,
                      'cpu_validation': manifest['cpu_validation']}))


if __name__ == '__main__':
    main()
