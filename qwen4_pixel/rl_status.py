"""Read only actual native GRPO lifecycle, model-ready, update and reward records."""
import json
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def collect(sft):
    workflow = read(Path(sft) / 'active_workflow.json') or {}
    if not workflow.get('rl_plan'):
        return None
    plan = read(Path(workflow['rl_plan']))
    life = read(Path(workflow['rl_training_lifecycle'])) or {}
    output = Path(plan['output'])
    ready = list(output.glob('model_ready_rank*.json'))
    first = read(output / 'first_update.json')
    logs = sorted(output.glob('v*/logging.jsonl'), key=lambda p: p.stat().st_mtime)
    metrics = []
    if logs:
        text = logs[-1].read_text()
        lines = text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
        metrics = [json.loads(line) for line in lines if line.strip()]
    latest = metrics[-1] if metrics else {}
    raw_step = latest.get('global_step/max_steps')
    step = int(str(raw_step).split('/')[0]) if raw_step else latest.get('step')
    verified = bool(first and first['policy_delta_l1'] > 0 and first['sampled_reference_unchanged'])
    if verified and step is None:
        step = first['optimizer_step']
    phase = ('failed' if life.get('status') == 'failed' else
             'updating_verified' if verified else 'sampling_or_reward' if len(ready) == 8 else 'loading')
    if life.get('status') == 'complete' and life.get('exit_code') == 0 and step == 100 and verified:
        phase = 'complete'
    queue = Path(plan['queue'])
    requests = list((queue / 'requests').glob('*.json'))
    responses = [read(p) for p in (queue / 'responses').glob('*.json')]
    known = [r for r in responses if r.get('reward') is not None]
    labels = {'loading': '加载 policy / reference', 'sampling_or_reward': '采样、执行与奖励计算',
              'updating_verified': '已核验真实更新', 'failed': '进程失败，待处理', 'complete': '训练完成'}
    return {'observed_at': time.time(), 'run_name': plan['run_name'], 'source_step': plan['source_step'],
            'phase': phase, 'phase_label': labels[phase], 'gpu_count': 8, 'sampling_backend': 'Transformers native',
            'framework': plan.get('framework', 'ms-swift GRPO FSDP2'),
            'loaded_ranks': len(ready), 'optimizer_steps': step, 'planned_steps': 100,
            'first_update_verified': verified, 'first_update': first,
            'source_only_training_rows': 512, 'group_size': 8, 'learning_rate': 1e-6, 'beta': .01,
            'requested_candidates': len(requests), 'completed_outcomes': len(known),
            'pending_outcomes': len(requests) - len(known),
            'known_reward_mean': sum(r['reward'] for r in known) / len(known) if known else None,
            'latest_metrics': latest,
            'lifecycle': {k: life.get(k) for k in ('status', 'started_at', 'ended_at', 'exit_code')},
            'reward_weights': plan['reward_weights']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sft', required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.sft), ensure_ascii=False, indent=2))
