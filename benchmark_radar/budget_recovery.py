"""Finalize a known valid artifact when the final budgeted response was unavailable."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from benchmark_radar.agentic_core import NAME, MODEL, PROTOCOL
from benchmark_radar.run import read, sha, write, judge


def valid_budget_fallback(pending, final_call, previous_execution, *, final_reply_available):
    if pending.get('status') != 'service_pending':
        raise ValueError('Only an unresolved episode can be finalized')
    if final_call.get('logical_call') != 3 or final_reply_available:
        raise ValueError('Budget must be exhausted with no delivered final action')
    if previous_execution.get('status') != 'passed' or not previous_execution.get('output'):
        raise ValueError('A known valid prior artifact is required; unknown is not a zero score')
    return previous_execution['output']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    root = Path(plan['root'])
    task = next(t for t in map(json.loads, (root / 'inputs/tasks.jsonl').read_text().splitlines()) if t['id'] == args.case)
    case = root / 'generation' / NAME / 'cases' / task['id']
    pending = read(case / 'result.json')
    last = case / 'turn_2'
    error = read(last / 'attempt_0_error.json')
    if error is None or error['error'] != "Unsupported upstream finish reason: ''":
        raise ValueError('This recovery is bound to the observed empty finish reason')
    first = case / 'turn_1'
    execution = read(first / 'execution.json')
    output = valid_budget_fallback(pending, read(last / 'call_started.json'), execution,
                                  final_reply_available=(last / 'visible_answer.txt').exists() or (last / 'action.json').exists())
    if sha(task['image']) != task['source_sha256'] or not Path(output).is_file():
        raise ValueError('Actual source and prior valid image must remain available')
    if any(pending.get(k) != task[k] for k in ('id', 'instruction', 'source_sha256')):
        raise ValueError('Pending episode is a different case')
    action = read(first / 'action.json')
    metadata = read(first / 'call_metadata.json')
    if metadata['native_model'] != 'gpt-6.1-sol__dev' or action['decision'] != 'refine':
        raise ValueError('Prior valid refinement identity differs')
    record_file = case / 'budget_recovery/previous_service_pending.json'
    if record_file.exists():
        raise ValueError('Recovery already recorded; do not replay')
    write(record_file, pending)
    result = {k: task[k] for k in ('id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction')}
    result.update(model=NAME, actor_model=MODEL, protocol=PROTOCOL, status='generated', image=output,
                  model_call_complete=False, episode_complete=True, logical_model_calls=3,
                  initial_reply_reused=True, unavailable_final_model_response=True,
                  end_reason='call_budget_exhausted_with_unavailable_response', finished_at=time.time(),
                  selection='last valid transaction at exhausted budget; no judge selection; no fourth call',
                  provenance=read(case / 'baseline_provenance.json'),
                  turns=[{'round': 1, 'decision': 'refine', 'reason': action.get('reason'),
                          'execution': execution, 'current_image': output, 'call_metadata': metadata},
                         {'round': 2, 'decision': 'transport_error', 'error': error['error'],
                          'model_response_unknown': True, 'call_metadata': None}])
    write(case / 'result.json', result)
    write(case / 'budget_recovery/receipt.json', {'at': time.time(), 'previous_pending_sha256': sha(record_file),
          'final_image_sha256': sha(output), 'last_call_started_sha256': sha(last / 'call_started.json'),
          'actor_calls_added': 0, 'model_response_unknown': True, 'code_release': str(Path(__file__).resolve().parents[1])})
    code = Path(__file__).resolve().parents[1]
    for path in (code / 'scripts', code / 'benchmarks/five_suite_20261128', code / 'rl'):
        sys.path.insert(0, str(path))
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = plan['api_auth_file']
    from api_probe import native_call
    from qwen4_pixel.judge_pacing import JudgeRequestPacer
    import benchmark_radar.run as grader
    grader.JUDGE_NATIVE_CALL = JudgeRequestPacer(2, 30).wrap(native_call)
    from benchmark_radar.agentic import score_episode, summarize
    score_episode(task, plan, judge)
    summary = summarize(plan)
    write(root / 'finalized.json', {'at': time.time(), 'summary': summary, 'budget_recovery_case': task['id']})
    print(json.dumps({'case': task['id'], 'actor_calls_added': 0,
                      'completed_pairs': summary['completed_pairs'], 'all_complete': summary['all_complete']}, indent=2))


if __name__ == '__main__':
    main()
