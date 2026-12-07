"""Advance the fine-tuned-checkpoint evaluation pipeline one stage at a time (idempotent)."""
import argparse
import glob
import json
import subprocess
import time
import hashlib
from pathlib import Path

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
SFT = RUNS / 'qwen4_standard_sft_20261207'
RADAR = RUNS / 'radar_bench500_v1'
BASE = RUNS / 'qwen4_models/Qwen4-35B-A3B-849378c8'
ROOTFS = RUNS / 'qwen4_runtime/vllm_qwen4_image/rootfs/usr'
MANAGED = RUNS / 'code_releases/a04747681b1ffebe1a73df29606f0f796050dd10/benchmarks/five_suite_20261128/managed_process.py'
V2EN = '/mnt/bn/embodied-lf3/masiyuan/v2en_repro/.venv_known_good_sft/bin/python'
JOB = ('3511c384488c61d3', '466335342', 'trial-466335342-trialrun-466335342-worker-0')


def q(value):
    return "'" + str(value).replace("'", "'\\''") + "'"


def remote(exec_, timeout=60, job=JOB):
    return subprocess.run(['/usr/bin/python3', str(SFT / 'remote.py'), '--job', job[0], '--trial', job[1],
                           '--pod', job[2], '--timeout', str(timeout), '--exec', exec_],
                          capture_output=True, text=True)


def lifecycle(tag, stage):
    files = sorted(SFT.glob(f'lifecycle_eval_{tag}_{stage}*.json'), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text()) if files else None


def launch(tag, stage, argv, env, job=JOB):
    cli = '/home/tiger/.merlin-cli/bin/merlin-cli'
    current = subprocess.run([cli, '--control-plane', 'cn', 'job-v2', 'runs', 'get', '--json',
                              json.dumps({'sid': job[0]})], capture_output=True, text=True, check=True)
    data = json.loads(current.stdout)['data']
    if data['sid'] != job[0] or data['status'] != 'running' or data['runtime_context']['trial_id'] != job[1]:
        raise ValueError('Evaluation job is not running on the bound trial')
    pods = subprocess.run([cli, '--control-plane', 'cn', 'job-v2', 'run-trial-pods', 'list', '--json',
                           json.dumps({'filter': {'trial_sid_any': [job[1]]}})],
                          capture_output=True, text=True, check=True)
    if not any(p['pod_name'] == job[2] and p['job_run_sid'] == job[0] and p['status'] == 1
               for p in json.loads(pods.stdout)['data']):
        raise ValueError('Bound evaluation pod is not active')
    number = len(list(SFT.glob(f'lifecycle_eval_{tag}_{stage}*.json'))) + 1
    state = SFT / f'lifecycle_eval_{tag}_{stage}_v{number}.json'
    # Stage environment belongs to the supervised command only; the supervisor keeps its own Python.
    binding = {'QWEN_PIXEL_EVAL_JOB_RUN_ID': job[0], 'QWEN_PIXEL_EVAL_TRIAL_ID': job[1],
               'QWEN_PIXEL_EVAL_POD_NAME': job[2]}
    inner = ['/usr/bin/env', *[k + '=' + v for k, v in {**binding, **env}.items()], *argv]
    command = ' '.join(q(x) for x in ['env', 'PYTHONDONTWRITEBYTECODE=1', V2EN, str(MANAGED),
                                       '--state', str(state), '--', *inner])
    out = remote(command, job=job)
    return {'state': str(state), 'rc': out.returncode, 'accepted': '"accepted": true' in out.stdout,
            'error': out.stderr[-300:] if out.returncode else ''}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def advance_stream(spec, code_release, do_launch):
    output = RADAR / 'generation' / spec['name']
    summary = read(output / 'execution_summary.json')
    if summary and summary.get('execution_complete'):
        return {'stage': 'complete', 'summary': summary}
    life = lifecycle(spec['tag'], 'stream_execute')
    if life and life.get('status') in {'running', 'starting'}:
        return {'stage': 'running', 'summary': summary}
    if life and life.get('status') == 'failed':
        return {'stage': 'failed', 'summary': summary}
    if not do_launch:
        return {'stage': 'not_started', 'summary': summary}
    legacy = lifecycle(spec['tag'], 'execute')
    if legacy and legacy.get('status') in {'starting', 'running'}:
        return {'stage': 'legacy_executor_running'}
    argv = [V2EN, '-u', str(Path(code_release) / 'qwen4_pixel/stream_execute.py'),
            '--tasks', str(RADAR / 'inputs/tasks.jsonl'), '--output', str(output),
            '--name', spec['name'], '--runtime', str(SFT / 'runtime' / ('eval_' + spec['tag'] + '_stream')),
            '--workers', '8', '--interval', '15']
    return launch(spec['tag'], 'stream_execute', argv,
                  {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                   'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}, tuple(spec.get('job', JOB)))


def advance(spec, code_release, do_launch=True, earlier=None):
    tag, name = spec['tag'], spec['name']
    job = tuple(spec.get('job', JOB))
    report = {'name': name, 'at': time.time(), 'job_run_id': job[0], '_generate_launched': False}
    merged = Path(spec.get('merged_directory', SFT / spec['merged']))
    adapter = SFT / spec['adapter']
    script = Path(code_release) / 'qwen4_pixel/evaluate_sft_lora.py'
    # 1) export + merge
    if not (merged / 'merge_receipt.json').is_file():
        life = lifecycle(tag, 'merge')
        if life and life['status'] == 'running':
            report['merge'] = 'running'
            return report
        if life and life['status'] == 'failed':
            report['merge'] = 'failed: see ' + str(SFT / f'lifecycle_eval_{tag}_merge_v{life.get("number", "")}.log')
            report['merge'] = 'failed'
            return report
        if not do_launch:
            report['merge'] = 'not_started'
            return report
        if spec.get('checkpoint'):
            checkpoint = Path(spec['checkpoint'])
            marker_path = Path(spec['source_marker'])
            if hashlib.sha256(marker_path.read_bytes()).hexdigest() != spec['source_marker_sha256']:
                raise ValueError('Checkpoint ready marker changed')
        else:
            run = sorted(p for p in (SFT / 'runs' / spec['run']).iterdir() if p.name.startswith('v'))[-1]
            checkpoint = run / f'checkpoint-{spec["step"]}' / 'pytorch_model_fsdp_0'
        if not (checkpoint / '.metadata').is_file():
            report['merge'] = 'checkpoint_missing: ' + str(checkpoint)
            return report
        py = SFT / 'env/bin/python'
        inner = (f'{q(py)} -u {q(script)} --stage export --checkpoint {q(checkpoint)} --adapter {q(adapter)} '
                 f'--lora-alpha {spec["alpha"]} && {q(py)} -u {q(script)} --stage merge --model {q(BASE)} '
                 f'--adapter {q(adapter)} --output {q(merged)}')
        (SFT / 'runtime' / f'eval_{tag}_merge').mkdir(parents=True, exist_ok=True)
        env = {'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '16',
               'TMPDIR': str(SFT / 'runtime' / f'eval_{tag}_merge')}
        report['merge'] = launch(tag, 'merge', ['bash', '-c', inner], env, job=job)
        return report
    report['merge'] = 'complete'
    output = RADAR / 'generation' / name
    if (output / 'eval_run.json').is_file():
        report['execute'] = advance_stream(spec, code_release, do_launch)
    exit_info = read(output / 'generation_exit.json') if output.is_dir() else None
    # 2) generate with vLLM
    if not (exit_info and exit_info.get('stage') in ('generate', 'execute') and exit_info.get('exit_code') == 0):
        life = lifecycle(tag, 'generate')
        if life and life['status'] == 'running':
            report['generate'] = 'running'
            return report
        if life and life['status'] == 'failed' and len(list(SFT.glob(f'lifecycle_eval_{tag}_generate*.json'))) >= 4:
            report['generate'] = 'failed'
            return report
        if not do_launch:
            report['generate'] = 'not_started'
            return report
        # One vLLM tensor-parallel server owns all eight GPUs at a time. A launch from this
        # same pass counts too: its receipt may not be visible on this mount yet.
        live = []
        for path in SFT.glob('lifecycle_eval_*_generate*.json'):
            data = json.loads(path.read_text())
            if data.get('status') not in ('starting', 'running'):
                continue
            # Older receipts belong to the original evaluation allocation.
            owner = next((x.split('=', 1)[1] for x in data.get('command', [])
                          if x.startswith('QWEN_PIXEL_EVAL_JOB_RUN_ID=')), JOB[0])
            if owner == job[0]:
                live.append(path)
        launched_here = any(r.get('_generate_launched') and r.get('job_run_id') == job[0]
                            for r in (earlier or []))
        if live or launched_here:
            report['generate'] = 'waiting_for_gpu'
            return report
        if output.exists():
            report['generate'] = 'stale_output_needs_review: ' + str(output)
            return report
        if spec.get('primary_experiment'):
            check = remote('nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits',
                           timeout=30, job=job)
            free = [int(line.split(',')[1].strip()) for line in check.stdout.splitlines()
                    if len(line.split(',')) == 2 and line.split(',')[0].strip().isdigit()]
            required_free = 32 * 1024 if not spec.get('enforce_eager', True) else 24 * 1024
            if check.returncode or len(free) != 8 or min(free) < required_free:
                report['generate'] = 'waiting_for_gpu_memory'
                return report
        runtime = Path(spec.get('runtime_directory', SFT / 'runtime' / f'eval_{tag}_vllm'))
        ipc = f'/dev/shm/qw4-sft-{tag}'
        if not spec.get('primary_experiment'):
            for sub in ['hf', 'cache', 'cuda', 'torch_extensions', 'triton', 'vllm', 'inductor']:
                (runtime / sub).mkdir(parents=True, exist_ok=True)
        env = {'VLLM_RPC_BASE_PATH': ipc, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHOME': str(ROOTFS),
               'PYTHONPATH': str(ROOTFS / 'local/lib/python3.14/dist-packages'),
               'LD_LIBRARY_PATH': str(RUNS / 'runtime/cuda_compat13/usr/local/cuda-13.0/compat'),
               'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5,6,7', 'CUDA_HOME': str(ROOTFS / 'local/cuda-13.2'),
               'PATH': str(ROOTFS / 'local/cuda-13.2/bin') + ':/usr/local/bin:/usr/bin:/bin',
               'OMP_NUM_THREADS': '2', 'HF_ENDPOINT': 'https://hf-mirror.com', 'HF_HUB_DISABLE_XET': '1',
               'TMPDIR': ipc, 'HF_HOME': str(runtime / 'hf'), 'CUDA_CACHE_PATH': str(runtime / 'cuda'),
               'XDG_CACHE_HOME': str(runtime / 'cache'), 'TORCH_EXTENSIONS_DIR': str(runtime / 'torch_extensions'),
               'TRITON_CACHE_DIR': str(runtime / 'triton'), 'VLLM_CACHE_ROOT': str(runtime / 'vllm'),
               'TORCHINDUCTOR_CACHE_DIR': str(runtime / 'inductor'), 'QWEN_PIXEL_IPC_TMPDIR': ipc,
               'VLLM_WORKER_MULTIPROC_METHOD': 'spawn'}
        python = str(RUNS / 'qwen4_runtime/vllm_image_runner_v2/python3.14')
        args = ['--stage', 'generate', '--model', str(merged), '--name', name, '--tasks', str(RADAR / 'inputs/tasks.jsonl'),
                '--output', str(output), '--runtime', str(runtime), '--tensor-parallel', '8',
                '--batch-size', str(spec.get('batch_size', 16)),
                # The node is shared with another evaluation; leave room for its per-GPU allocation.
                '--gpu-memory-utilization', str(spec.get('gpu_memory_utilization', 0.75)),
                '--kv-cache-memory-bytes', str(spec.get('kv_cache_memory_bytes', 8 * 1024 ** 3))]
        args.append('--enforce-eager' if spec.get('enforce_eager', True) else '--no-enforce-eager')
        if spec.get('continuous_batching'):
            args.append('--continuous-batching')
        if spec.get('primary_experiment'):
            argv = ['bash', str(Path(code_release) / 'configs/qwen4_standard/run_vllm_runtime.sh'),
                    python, '-u', str(script), *args]
            env = {'PYTHONDONTWRITEBYTECODE': '1', 'QWEN_VLLM_ROOTFS': str(ROOTFS.parent),
                   'QWEN_VLLM_RUNTIME': str(runtime), 'QWEN_VLLM_COMPAT': str(SFT / 'cuda_compat13')}
            report['generate'] = launch(tag, 'generate', argv, env, job=job)
            report['_generate_launched'] = True
            return report
        # The node's loader cache holds an older CUDA 12.9 compat libcuda; stage our CUDA 13
        # compat libraries on local disk so they are always found first.
        compat = SFT / 'cuda_compat13'
        stage_env = {k: v for k, v in env.items() if k != 'LD_LIBRARY_PATH'}
        inner = ('LOCAL=/tmp/qwen4_cuda_compat_eval_$$; mkdir -p "$LOCAL"; '
                 'for a in 1 2 3 4 5; do cp -fL ' + q(str(compat)) + '/*.so* "$LOCAL"/ 2>/dev/null && break; sleep 2; done; '
                 '[ "$(ls "$LOCAL"/libcuda.so.1 "$LOCAL"/libnvidia-ptxjitcompiler.so.1 2>/dev/null | wc -l)" = 2 ] '
                 '|| { echo "CUDA compat staging failed" >&2; exit 3; }; '
                 'export LD_LIBRARY_PATH="$LOCAL"; exec env ' + ' '.join(k + '=' + q(v) for k, v in stage_env.items())
                 + ' ' + ' '.join(q(x) for x in [python, '-u', str(script), *args]))
        report['generate'] = launch(tag, 'generate', ['bash', '-c', inner], {'PYTHONDONTWRITEBYTECODE': '1'}, job=job)
        report['_generate_launched'] = True
        return report
    report['generate'] = 'complete'
    if 'execute' not in report:
        report['execute'] = advance_stream(spec, code_release, do_launch)
    report['status'] = 'ready_for_scoring_and_radar'
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--specs', type=Path, required=True)
    p.add_argument('--code-release', required=True)
    p.add_argument('--no-launch', action='store_true')
    a = p.parse_args()
    specs = json.loads(a.specs.read_text())
    results = []
    for spec in specs:
        # Share one pass state so a generate launched for an earlier spec blocks the next.
        report = advance(spec, a.code_release, not a.no_launch, results)
        results.append(report)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == '__main__':
    main()
