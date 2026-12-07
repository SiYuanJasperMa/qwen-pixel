"""Check the Qwen4 graph configuration on training-only inputs after the baseline ends."""
import argparse
import json
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import sha, write
from qwen4_pixel.eval_pipeline import launch, read, remote
from qwen4_pixel.main_workflow import baseline_ready

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
SFT = RUNS / 'qwen4_standard_sft_20261207'
ROOT = SFT / 'eval/performance_graph_r64'


def prepare_inputs(plan):
    tasks_file = ROOT / 'tasks.jsonl'
    if tasks_file.exists():
        return tasks_file
    data = read(SFT / 'data/manifest.json')
    source = Path(data['source'])
    if sha(source) != data['source_sha256']:
        raise ValueError('Frozen performance training source changed')
    rows, seen = [], set()
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            source_sha = sha(row['image'])
            identity = (source_sha, row['instruction'])
            if identity in seen:
                continue
            seen.add(identity)
            rows.append({'id': 'perf_train_' + str(row['id']), 'benchmark': 'Training-only performance',
                         'edit_type': 'performance', 'instruction': row['instruction'],
                         'image': row['image'], 'source_sha256': source_sha,
                         'source_group': row['id']})
            if len(rows) == 64:
                break
    if len(rows) != 64 or len({r['id'] for r in rows}) != 64:
        raise ValueError('A complete unique training-only performance cohort is required')
    ROOT.mkdir(parents=True, exist_ok=True)
    tasks_file.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    write(ROOT / 'input_manifest.json', {'cases': 64, 'tasks_sha256': sha(tasks_file),
          'source_training_sha256': data['source_sha256'], 'no_benchmark_cases': True,
          'no_target_or_answer_in_inputs': True})
    return tasks_file


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--no-launch', action='store_true')
    parser.add_argument('--hardware', choices=['h20', 'a800'], default='h20')
    parser.add_argument('--retry-init', action='store_true')
    parser.add_argument('--continuous-batching', action='store_true')
    parser.add_argument('--retry-request-bindings', action='store_true',
                        help='A separate training-only diagnostic attempt; archive the failed ID-binding test')
    args = parser.parse_args()
    suffix = '' if args.hardware == 'h20' else '_a800'
    variant = '_continuous' if args.continuous_batching else ''
    ROOT = SFT / ('eval/performance_graph_r64' + variant + suffix)
    tag = 'performance_r64_graph' + variant + suffix
    plan = read(args.plan)
    ready, progress = baseline_ready(plan)
    status = {'at': time.time(), 'hardware': args.hardware, 'baseline_evaluation': progress,
              'continuous_batching': args.continuous_batching}
    if not ready:
        status['state'] = 'waiting_for_baseline_evaluation'
    else:
        states = sorted(SFT.glob('lifecycle_eval_' + tag + '_generate*.json'),
                        key=lambda p: p.stat().st_mtime)
        life = read(states[-1]) if states else None
        output = ROOT / 'generation'
        memory_error = (life and life.get('status') == 'failed' and states and args.hardware == 'a800'
                        and 'less than desired GPU memory utilization' in states[-1].with_suffix('.log').read_text())
        binding_error = (life and life.get('status') == 'failed' and life.get('exit_code') == 1
                         and args.continuous_batching and len(states) == 1
                         and states[-1].with_suffix('.log').is_file()
                         and "ValueError: Unknown or duplicate completed vLLM request"
                         in states[-1].with_suffix('.log').read_text())
        if binding_error and args.retry_request_bindings:
            if list(output.glob('cases/*/call_metadata.json')):
                raise ValueError('Do not regenerate any recorded performance completion')
            if output.exists():
                output.rename(ROOT / 'failed_request_binding_attempt_1')
            write(ROOT / 'binding_fix_attempt.json', {'previous_attempt_failed': True,
                  'previous_lifecycle': str(states[-1]),
                  'previous_started_calls': len(list((ROOT / 'failed_request_binding_attempt_1').glob('cases/*/call_started.json'))),
                  'previous_recorded_completions': 0, 'training_only_diagnostic': True,
                  'formal_benchmark_replayed': False, 'code_commit': CODE.name})
            life = None
        if (life and (life.get('status') == 'unverified_terminated' or memory_error) and args.retry_init
                and len(states) < 3):
            if list(output.glob('cases/*/call_started.json')):
                raise ValueError('Do not replay any already started performance call')
            if output.exists():
                output.rename(ROOT / f'initialization_attempt_{len(states)}')
            life = None
        if life:
            status['state'] = life['status']
            if life['status'] == 'complete' and life.get('exit_code') == 0:
                summary = read(output / 'generation_summary.json')
                metadata = [read(f) for f in output.glob('cases/*/call_metadata.json')]
                if len(metadata) != 64 or not summary['complete']:
                    raise ValueError('Incomplete performance outputs')
                tokens = sum(r['output_tokens'] for r in metadata)
                status.update(output_tokens=tokens, elapsed_seconds=summary['elapsed_seconds'],
                              output_tokens_per_second=tokens/summary['elapsed_seconds'],
                              model_ready=read(output / 'model_ready.json'))
                if args.continuous_batching:
                    baseline_root = SFT / ('eval/performance_graph_r64' + suffix) / 'generation'
                    baseline_summary = read(baseline_root / 'generation_summary.json')
                    baseline_ready_info = read(baseline_root / 'model_ready.json')
                    fields = ['tasks_sha256', 'model', 'tensor_parallel', 'batch_size',
                              'max_new_tokens', 'max_model_len', 'image_max_pixels',
                              'enforce_eager', 'gpu_memory_utilization', 'kv_cache_memory_bytes']
                    if not all(status['model_ready'][f] == baseline_ready_info[f] for f in fields):
                        raise ValueError('Continuous-batching comparison inputs or configuration differ')
                    identical = sum((output / 'cases' / r['id'] / 'raw_token_ids.json').read_bytes()
                                    == (baseline_root / 'cases' / r['id'] / 'raw_token_ids.json').read_bytes()
                                    for r in [json.loads(l) for l in (ROOT / 'tasks.jsonl').read_text().splitlines()])
                    status.update(same_input_comparison=True, identical_outputs=identical,
                                  baseline_elapsed_seconds=baseline_summary['elapsed_seconds'],
                                  elapsed_speedup=baseline_summary['elapsed_seconds']/summary['elapsed_seconds'],
                                  first_result_seconds=summary.get('first_result_seconds'))
        elif not args.no_launch:
            job = tuple(plan['evaluation_jobs'][0 if args.hardware == 'h20' else 1])
            memory = remote('nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits',
                            timeout=30, job=job)
            values = [int(line.split(',')[1]) for line in memory.stdout.splitlines()
                      if len(line.split(',')) == 2 and line.split(',')[0].strip().isdigit()]
            if memory.returncode or len(values) != 8 or min(values) < 32*1024:
                status['state'] = 'waiting_for_free_evaluation_gpus'
            else:
                if args.continuous_batching:
                    reference = SFT / ('eval/performance_graph_r64' + suffix)
                    reference_life = sorted(SFT.glob('lifecycle_eval_performance_r64_graph' + suffix + '_generate*.json'),
                                            key=lambda p: p.stat().st_mtime)
                    reference_state = read(reference_life[-1]) if reference_life else None
                    if not reference_state or reference_state.get('status') != 'complete':
                        raise ValueError('The reference generator must finish before its continuous comparison')
                    ROOT.mkdir(parents=True, exist_ok=True)
                    tasks = ROOT / 'tasks.jsonl'
                    if not tasks.exists():
                        tasks.write_bytes((reference / 'tasks.jsonl').read_bytes())
                    if sha(tasks) != sha(reference / 'tasks.jsonl'):
                        raise ValueError('Performance comparison task set changed')
                else:
                    tasks = prepare_inputs(plan)
                # Keep the hardware cache from the reference run, while request outputs
                # and PID-specific IPC remain independent.
                runtime = Path(plan.get('runtime_directory', SFT / 'runtime')) / ('performance_r64_graph' + suffix)
                rootfs = RUNS / 'qwen4_runtime/vllm_qwen4_image/rootfs'
                python = RUNS / 'qwen4_runtime/vllm_image_runner_v2/python3.14'
                argv = ['bash', str(CODE / 'configs/qwen4_standard/run_vllm_runtime.sh'), str(python), '-u',
                        str(CODE / 'qwen4_pixel/evaluate_sft_lora.py'), '--stage', 'generate',
                        '--model', str(SFT / 'eval/merged/lora_r64_step500'),
                        '--name', 'Qwen4-r64-step500-performance-graph' + variant + '-' + args.hardware, '--tasks', str(tasks),
                        '--output', str(output), '--runtime', str(runtime), '--expected-count', '64',
                        '--batch-size', '32', '--tensor-parallel', '8', '--no-enforce-eager',
                        '--kv-cache-memory-bytes', str(8*1024**3), '--gpu-memory-utilization',
                        '.60' if args.hardware == 'a800' else '.75']
                if args.continuous_batching:
                    argv.append('--continuous-batching')
                status['launch'] = launch(tag, 'generate', argv,
                                         {'QWEN_VLLM_ROOTFS': str(rootfs), 'QWEN_VLLM_RUNTIME': str(runtime),
                                          'QWEN_VLLM_COMPAT': str(SFT / 'cuda_compat13')}, job=job)
                status['state'] = 'launch_requested'
        else:
            status['state'] = 'ready'
    write(SFT / ('performance_workflow_status' + variant + suffix + '.json'), status)
    print(json.dumps(status, ensure_ascii=False))


if __name__ == '__main__':
    main()
