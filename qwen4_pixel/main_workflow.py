"""Start the r128 two-epoch recipe only after the existing evaluation completes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import shlex
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.eval_pipeline import launch, read, remote
from qwen4_pixel.io import sha, write

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
SFT = RUNS / 'qwen4_standard_sft_20261207'
RADAR = RUNS / 'radar_bench500_v1'


def baseline_ready(plan):
    tasks = [json.loads(line) for line in (RADAR / 'inputs/tasks.jsonl').read_text().splitlines() if line.strip()]
    if len(tasks) != 500 or sha(RADAR / 'inputs/tasks.jsonl') != plan['benchmark_tasks_sha256']:
        raise ValueError('Baseline cohort changed')
    progress = {}
    for name in plan['baseline_models']:
        root = RADAR / 'generation' / name
        exit_info = read(root / 'generation_exit.json')
        resolved = 0
        for task in tasks:
            record = read(RADAR / 'scores' / name / (task['id'] + '.json'))
            if record:
                if (record['source_sha256'] != task['source_sha256'] or record['instruction'] != task['instruction']
                        or record.get('model') != name or record.get('id') != task['id']):
                    raise ValueError('Baseline score identity mismatch')
                resolved += record.get('status') in {'judged', 'method_failure'}
        done = bool(exit_info and exit_info.get('exit_code') == 0 and
                    exit_info.get('scheduled') == 500 and resolved == 500)
        progress[name] = {'resolved': resolved, 'expected': 500, 'generation_exited': bool(exit_info),
                          'ready': done}
    return all(r['ready'] for r in progress.values()), progress


def life(stage):
    paths = sorted(SFT.glob('lifecycle_eval_primary_r128_' + stage + '*.json'),
                   key=lambda p: p.stat().st_mtime)
    return (read(paths[-1]), paths[-1]) if paths else (None, None)


def native_receipt(plan, phase, last_step, first_step=1):
    roots = sorted((Path(plan.get('runs_directory', SFT / 'runs')) / phase).glob('v*'))
    if not roots:
        raise ValueError('Native probe output directory is missing')
    run = roots[-1]
    scope = read(run / 'trainability_receipt.json')
    rows = [json.loads(line) for line in (run / 'logging.jsonl').read_text().splitlines() if line.strip()]
    losses = [r for r in rows if 'loss' in r]
    if not scope or scope.get('lora_rank') != 128 or scope.get('lora_alpha') != 256:
        raise ValueError('Native probe did not verify the requested adapter scope')
    if not losses or not all(math.isfinite(float(r['loss'])) for r in losses):
        raise ValueError('Native probe loss is missing or non-finite')
    observed = [int(r['global_step/max_steps'].split('/')[0]) for r in losses]
    if max(observed) != last_step or min(observed) < first_step:
        raise ValueError('Native probe did not advance from the expected step')
    checkpoint = run / ('checkpoint-' + str(last_step))
    marker = read(checkpoint / 'qwen_pixel_ready.json')
    if not marker or marker.get('step') != last_step:
        raise ValueError('Native probe checkpoint readback is unverified')
    return {'run': str(run), 'checkpoint': str(checkpoint), 'last_step': last_step,
            'first_logged_step': min(observed), 'loss': float(losses[-1]['loss']), 'scope': scope}


def gpu_ready(plan):
    result = remote('nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader,nounits',
                    timeout=30, job=tuple(plan['training_job']))
    if result.returncode:
        return False, {'error': result.stderr[-500:]}
    rows = []
    for line in result.stdout.splitlines():
        fields = line.split(',')
        if len(fields) == 3 and fields[0].strip().isdigit():
            rows.append({'index': int(fields[0]), 'model': fields[1].strip(), 'free_mib': int(fields[2])})
    okay = (len(rows) == 8 and {r['index'] for r in rows} == set(range(8))
            and all('H20' in r['model'] and r['free_mib'] >= 80 * 1024 for r in rows))
    return okay, {'gpus': rows, 'minimum_free_mib': 80 * 1024}


def launch_training(plan, plan_path, stage, run, extra):
    runtime = Path(plan.get('runtime_directory', SFT / 'runtime')) / ('primary_' + stage)
    env = {'SFT_PYTHON': str(SFT / 'env/bin/python'), 'MODEL_DIR': plan['model_directory'],
           'DATA_FILE': plan['training_file'] if stage == 'main' else plan['probe_file'],
           'OUTPUT_DIR': str(Path(plan.get('runs_directory', SFT / 'runs')) / run), 'SFT_RUNTIME': str(runtime),
           'SFT_CUDA_COMPAT': str(SFT / 'cuda_compat13'),
           'SFT_PORT': str(29643), 'SFT_GPUS': '0,1,2,3,4,5,6,7',
           'QWEN_PIXEL_CODE_RELEASE': str(CODE), 'QWEN_PIXEL_MAIN_PLAN': str(plan_path),
           'QWEN_PIXEL_MAIN_PHASE': stage, 'HF_HUB_DISABLE_XET': '1'}
    if plan.get('modelscope_shared_cache'):
        env['SFT_SHARED_MODELSCOPE_CACHE'] = plan['modelscope_shared_cache']
    return launch('primary_r128', stage,
                  ['bash', str(CODE / 'configs/qwen4_standard/lora_fsdp2_r128_e2.sh'), *extra],
                  env, job=tuple(plan['training_job']))


def register_checkpoints(plan):
    """Keep every main checkpoint as a separately identified benchmark actor."""
    specs_file = SFT / 'eval/specs.json'
    specs = read(specs_file)
    names = {s['name'] for s in specs}
    added = []
    markers = sorted(Path(plan['marker_directory']).glob('step-*.json'))
    for marker_file in markers:
        marker = read(marker_file)
        if marker.get('phase') != 'main' or not marker.get('ready'):
            continue
        if marker['data_sha256'] != plan['training_data_sha256'] or marker['rank'] != 128:
            raise ValueError('Main checkpoint belongs to another experiment')
        checkpoint = Path(marker['checkpoint'])
        if sha(checkpoint / 'trainer_state.json') != marker['trainer_state_sha256']:
            raise ValueError('Main checkpoint state changed')
        step = marker['step']
        name = f'Qwen4-LoRA-r128-step{step}'
        if name in names:
            continue
        node = plan['evaluation_jobs'][len([s for s in specs if s.get('run') == plan['run']]) % len(plan['evaluation_jobs'])]
        suffix = '_a800' if node == plan['evaluation_jobs'][1] else ''
        performance = read(SFT / ('performance_workflow_status' + suffix + '.json')) or {}
        graphs_verified = (performance.get('state') == 'complete'
                           and (performance.get('model_ready') or {}).get('effective_breakable_cudagraph') is True)
        continuous = read(SFT / ('performance_workflow_status_continuous' + suffix + '.json')) or {}
        continuous_verified = (graphs_verified and continuous.get('state') == 'complete'
                               and continuous.get('same_input_comparison') is True
                               and continuous.get('elapsed_speedup', 0) > 1)
        spec = {'name': name, 'label': f'Qwen4 + LoRA r128 (step {step})', 'run': plan['run'],
                'step': step, 'alpha': 256, 'checkpoint': str(checkpoint / 'pytorch_model_fsdp_0'),
                'source_marker': str(marker_file), 'source_marker_sha256': sha(marker_file),
                'adapter': f'main_eval/adapters/r128_step{step}', 'merged': f'main_eval/merged/r128_step{step}',
                'tag': f'r128_{step}', 'job': node, 'gpu_memory_utilization': .75,
                'kv_cache_memory_bytes': 8 * 1024 ** 3, 'primary_experiment': True}
        if plan.get('merged_directory'):
            spec['merged_directory'] = str(Path(plan['merged_directory']) / f'r128_step{step}')
        # The same architecture uses the validated hardware-specific kernel cache.
        # PID-specific IPC remains separate in run_vllm_runtime.sh.
        spec['runtime_directory'] = str(Path(plan.get('runtime_directory', SFT / 'runtime'))
                                        / ('performance_r64_graph' + suffix))
        spec.update(enforce_eager=not graphs_verified, batch_size=32 if graphs_verified else 16,
                    continuous_batching=continuous_verified)
        if suffix == '_a800':
            spec['gpu_memory_utilization'] = .60
        specs.append(spec)
        names.add(name)
        added.append(name)
    if added:
        write(specs_file, specs)
    cleanup_completed_merges(plan, specs)
    return added


def cleanup_completed_merges(plan, specs):
    """Remove only rebuildable merged copies after their full cohort is scored."""
    if not plan.get('merged_directory'):
        return
    allowed_root = Path(plan['merged_directory']).resolve()
    for spec in specs:
        if not spec.get('primary_experiment') or not spec.get('merged_directory'):
            continue
        merged = Path(spec['merged_directory']).resolve()
        if merged.parent != allowed_root or not merged.name.startswith('r128_step'):
            raise ValueError('Merged-cache cleanup escaped the main experiment directory')
        weights = list(merged.glob('*.safetensors'))
        if not weights:
            continue
        exited = read(RADAR / 'generation' / spec['name'] / 'generation_exit.json')
        scores = [read(RADAR / 'scores' / spec['name'] / (task['id'] + '.json'))
                  for task in [json.loads(l) for l in (RADAR / 'inputs/tasks.jsonl').read_text().splitlines() if l.strip()]]
        if (not exited or exited.get('exit_code') != 0 or len(scores) != 500
                or any(not s or s.get('status') not in {'judged', 'method_failure'} for s in scores)):
            continue
        source = Path(spec['checkpoint'])
        adapter = SFT / spec['adapter'] / 'adapter_model.safetensors'
        if not (source / '.metadata').is_file() or not adapter.is_file():
            raise ValueError('Cannot remove a merge without its source checkpoint and adapter')
        script = ('from pathlib import Path; import json,time; p=Path(' + repr(str(merged)) + '); '
                  'assert p.parent==Path(' + repr(str(allowed_root)) + '); '
                  'files=list(p.glob("*.safetensors")); size=sum(f.stat().st_size for f in files); '
                  '[f.unlink() for f in files]; '
                  '(p/"rebuildable_cache_removed.json").write_text(json.dumps({"at":time.time(),'
                  '"bytes":size,"source_checkpoint":' + repr(str(source)) + ','
                  '"all_500_scores_and_original_replies_retained":True})); print(size)')
        result = remote('python3 -c ' + shlex.quote(script), timeout=60, job=tuple(spec['job']))
        if result.returncode:
            raise ValueError('Completed merge-cache cleanup failed: ' + result.stderr[-400:])


def advance(plan, plan_path, do_launch):
    status = {'at': time.time(), 'run': plan['run'], 'rank': 128, 'alpha': 256,
              'epochs': 2, 'steps': 5030, 'training_job': plan['training_job'], 'code_commit': CODE.name}
    ready, progress = baseline_ready(plan)
    status['baseline_evaluation'] = progress
    if not ready:
        return status | {'state': 'waiting_for_baseline_evaluation'}
    if sha(plan['training_file']) != plan['training_data_sha256'] or sha(plan['probe_file']) != plan['probe_sha256']:
        raise ValueError('Frozen training or probe data changed')
    current, path = life('main')
    if current:
        added = register_checkpoints(plan)
        return status | {'state': 'main_' + current['status'], 'main_lifecycle': str(path),
                         'registered_checkpoints': added, 'exit_code': current.get('exit_code')}
    for stage, run, steps, first in [('probe', plan.get('probe_run', 'primary_r128_probe_v1'), 8, 1),
                                     ('resume', plan.get('resume_run', 'primary_r128_resume_v1'), 8, 5)]:
        current, path = life(stage)
        if current:
            if current['status'] in {'running', 'starting'}:
                return status | {'state': stage + '_running', 'lifecycle': str(path)}
            if current['status'] == 'complete' and current.get('exit_code') == 0:
                receipt = native_receipt(plan, run, steps, first)
                status[stage + '_receipt'] = receipt
                continue
            allowed_retry = (stage == 'probe' and plan.get('retry_probe_after_storage_fix')
                             and current.get('error_type') == 'DiskQuotaExceeded'
                             and len(list(SFT.glob('lifecycle_eval_primary_r128_probe*.json'))) < 2)
            if stage == 'resume' and plan.get('retry_resume_after_structure_fix'):
                allowed_retry = (current.get('status') == 'failed' and current.get('exit_code') == 1
                                 and path.with_suffix('.log').is_file()
                                 and "SwiftModel.load_state_dict() got an unexpected keyword argument 'assign'"
                                 in path.with_suffix('.log').read_text()
                                 and len(list(SFT.glob('lifecycle_eval_primary_r128_resume*.json'))) < 2)
            if stage == 'resume' and plan.get('retry_resume_after_manifest_path_fix'):
                allowed_retry = allowed_retry or (
                    current.get('status') == 'failed' and current.get('exit_code') == 1
                    and path.with_suffix('.log').is_file()
                    and "No such file or directory: 'main_experiment_plan.json'" in path.with_suffix('.log').read_text()
                    and len(list(SFT.glob('lifecycle_eval_primary_r128_resume*.json'))) < 3)
            if not allowed_retry:
                return status | {'state': stage + '_failed', 'lifecycle': str(path)}
        available, usage = gpu_ready(plan)
        status['gpu_check'] = usage
        if not available or not do_launch:
            return status | {'state': 'waiting_for_free_training_gpus' if not available else stage + '_ready'}
        extra = ['--max_steps', '8', '--save_steps', '4', '--warmup_ratio', '0']
        if stage == 'resume':
            extra += ['--resume_from_checkpoint', str(Path(status['probe_receipt']['run']) / 'checkpoint-4')]
        status['launch'] = launch_training(plan, plan_path, stage, run, extra)
        return status | {'state': stage + '_launch_requested'}
    available, usage = gpu_ready(plan)
    status['gpu_check'] = usage
    if not available or not do_launch:
        return status | {'state': 'waiting_for_free_training_gpus' if not available else 'main_ready'}
    status['launch'] = launch_training(plan, plan_path, 'main', plan['run'], [])
    return status | {'state': 'main_launch_requested'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--no-launch', action='store_true')
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    plan = read(args.plan)
    if plan['rank'] != 128 or plan['epochs'] != 2 or plan['expected_steps'] != 5030:
        raise ValueError('Primary experiment differs from the authorized recipe')
    if not args.no_launch and CODE.name != plan['code_commit']:
        raise ValueError('Launch must use the exact committed main experiment release')
    status = advance(plan, args.plan, not args.no_launch)
    write(SFT / 'main_workflow_status.json', status)
    print(json.dumps(status, ensure_ascii=False))


if __name__ == '__main__':
    main()
