"""Training-only CPU program execution and immutable two-image outcome grading."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
for path in (CODE, CODE / 'scripts', CODE / 'rl', CODE / 'benchmarks/five_suite_20261128'):
    sys.path.insert(0, str(path))
from qwen4_pixel.io import write, sha
from qwen4_pixel.judge_pacing import JudgeRequestPacer
from full_grpo_protocol import (validate_edit_program, confirmed_program_failure, outcome_reward,
                                reclassified_pending_failure)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    queue, output = Path(plan['queue']), Path(plan['critic_output'])
    tasks = {r['id']: r for r in map(json.loads, Path(plan['tasks']).read_text().splitlines())}
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = plan['auth_file']
    from PIL import Image
    import api_probe
    import benchmark_radar.run as grader
    grader.JUDGE_NATIVE_CALL = JudgeRequestPacer(2, 30).wrap(api_probe.native_call)
    write(queue / 'critic_ready.json', {'source_step': 4500, 'workers': 1,
          'judge_model': 'GPT-5.6-Sol', 'source_only': True, 'at': time.time()})
    while True:
        for path in sorted((queue / 'requests').glob('*.json')):
            request = json.loads(path.read_text())
            key = request['key']
            identity = {k: v for k, v in request.items() if k != 'key'}
            if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != key:
                raise ValueError('Reward request hash differs')
            task = request['task']
            if tasks.get(task.get('id')) != task or task['split'] != 'train' or not task['no_target_input']:
                raise ValueError('Only protected training tasks are accepted')
            destination = queue / 'responses' / (key + '.json')
            previous = json.loads(destination.read_text()) if destination.exists() else {}
            if previous.get('reward') is not None:
                continue
            saved = output / key / 'execution.json'
            cached_execution = json.loads(saved.read_text()) if saved.exists() else {}
            recovered_failure = reclassified_pending_failure(previous, cached_execution)
            if previous and not recovered_failure and (not previous.get('rate_rejection') or time.time() - previous['at'] < 30):
                continue
            folder = output / key
            folder.mkdir(parents=True, exist_ok=True)
            if recovered_failure:
                write(folder / ('pending-reclassification-' + str(time.time_ns()) + '.json'),
                      {'previous_response': previous, 'execution_sha256': sha(saved),
                       'classifier_commit': CODE.name, 'reason': 'Confirmed program exception in cached execution'})
            if sha(task['image']) != task['source_sha256']:
                raise ValueError('Training source changed')
            code, format_pass, failure, judge, no_op = '', False, False, None, False
            saved = folder / 'execution.json'
            if saved.exists():
                execution = json.loads(saved.read_text())
                format_pass = execution.pop('_format_pass')
                failure = execution.pop('_known_failure') or confirmed_program_failure(execution)
            else:
                try:
                    code = validate_edit_program(api_probe.parse_answer(request['completion']))
                    api_probe.audit(code)
                    format_pass = True
                except (ValueError, SyntaxError, KeyError) as error:
                    execution = {'status': 'parse_error', 'output': None, 'error': str(error)[:300]}
                    failure = True
                if format_pass:
                    (folder / 'program.py').write_text(code)
                    try:
                        execution = api_probe.run_code(code, Path(task['image']), folder / 'edited.png')
                        failure = confirmed_program_failure(execution)
                    except Exception as error:
                        execution = {'status': 'unknown', 'output': None, 'error': str(error)[:300]}
                write(saved, {**execution, '_format_pass': format_pass, '_known_failure': failure})
            error, rejection = None, False
            if execution.get('status') == 'passed' and execution.get('output'):
                with Image.open(task['image']) as image:
                    original = image.convert('RGB')
                with Image.open(execution['output']) as image:
                    edited = image.convert('RGB')
                no_op = original.size == edited.size and original.tobytes() == edited.tobytes()
                try:
                    judge_key = hashlib.sha256(json.dumps({'source_sha256': task['source_sha256'],
                        'output_sha256': sha(execution['output']), 'instruction': task['instruction'],
                        'judge': 'GPT-5.6-Sol', 'protocol': 'paper_gpt56sol_two_image_low_v3'},
                        sort_keys=True).encode()).hexdigest()
                    value = grader.judge(task, execution['output'], {'judge_model': 'GPT-5.6-Sol'},
                                         output, queue / 'judge_raw' / (judge_key + '.json'))
                    judge = value['judge']
                except Exception as exc:
                    error = str(exc)[:400]
                    rejection = 'Raw-chat error' in error and '4055' in error and 'Too many requests' in error
                    if previous:
                        write(folder / ('failure-' + str(time.time_ns()) + '.json'), previous)
            result = outcome_reward(execution, judge, format_pass=format_pass,
                                    confirmed_failure=failure, no_op=no_op)
            write(destination, {'key': key, 'run_id': request['run_id'], 'step': request['step'],
                  'rank': request['rank'], 'task_id': task['id'], **result,
                  'error': error, 'rate_rejection': rejection, 'at': time.time()})
        time.sleep(2)


if __name__ == '__main__':
    main()
