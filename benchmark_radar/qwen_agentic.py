"""Evaluate Qwen through the identical bounded source-only refinement policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

CODE = Path(__file__).resolve().parents[1]
for path in (CODE, CODE / 'scripts', CODE / 'benchmarks/five_suite_20261128', CODE / 'rl'):
    sys.path.insert(0, str(path))
from benchmark_radar.agentic import Pending, run_episode, score_episode, summarize
from benchmark_radar.qwen_http import QwenCall
from benchmark_radar.run import read, sha, write, judge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--canary-only', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    root = Path(plan['root'])
    if sha(root / 'inputs/tasks.jsonl') != plan['tasks_sha256']:
        raise ValueError('The original 500-case manifest must remain unchanged')
    tasks = [json.loads(line) for line in (root / 'inputs/tasks.jsonl').read_text().splitlines()]
    if len(tasks) != 500 or len({t['id'] for t in tasks}) != 500:
        raise ValueError('Expected the original 500 unique official cases')
    for name in ('tmp', 'tiktoken'):
        (root / 'runtime' / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(QWEN_PIXEL_API_AUTH_PATH=plan['api_auth_file'],
                      TMPDIR=str(root / 'runtime/tmp'), TIKTOKEN_CACHE_DIR=plan['tiktoken_cache'])
    import tiktoken
    encoding = tiktoken.get_encoding('o200k_base')
    from api_probe import native_call
    from qwen4_pixel.judge_pacing import JudgeRequestPacer
    import benchmark_radar.run as grader
    grader.JUDGE_NATIVE_CALL = JudgeRequestPacer(2, 30).wrap(native_call)
    import requests
    session = requests.Session()
    session.trust_env = False
    response = session.get(plan['server_url'] + '/models', timeout=15)
    response.raise_for_status()
    if not any(model['id'] == plan['served_name'] for model in response.json()['data']):
        raise ValueError('Wrong local Qwen model is serving')
    call = QwenCall(plan)
    lock = threading.Lock()
    last_summary = [0.0]

    def scored(task):
        score_episode(task, plan, judge)
        with lock:
            # Scanning a shared filesystem for every completion stalls actors.
            # Publish aggregate progress at bounded intervals instead.
            if time.monotonic() - last_summary[0] >= 30:
                data = summarize(plan)
                last_summary[0] = time.monotonic()
                print(json.dumps({'model': plan['model_name'], 'completed_pairs': data['completed_pairs'],
                                  'all_complete': data['all_complete']}), flush=True)

    def one(task):
        try:
            run_episode(task, plan, call, encoding)
        except Pending as error:
            case = root / 'generation' / plan['model_name'] / 'cases' / task['id']
            write(case / 'result.json', {**task, 'model': plan['model_name'], 'status': 'service_pending',
                 'error': str(error)[:1000], 'image': None, 'model_call_complete': False,
                 'protocol': plan['protocol_id']})
        print(json.dumps({'model': plan['model_name'], 'case': task['id'], 'generation_terminal': True}), flush=True)

    canary = [task for task in tasks if task['id'] in set(plan['canary_ids'])]
    write(root / 'model_ready.json', {'at': time.time(), 'model': plan['baseline_model'],
          'served_name': plan['served_name'], 'code_release': str(CODE), 'canary_ids': plan['canary_ids']})
    with ThreadPoolExecutor(max_workers=plan['judge_workers']) as score_pool:
        score_futures = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(one, task): task for task in canary}
            for future in as_completed(futures):
                future.result()
                score_futures.append(score_pool.submit(scored, futures[future]))
        for future in as_completed(score_futures):
            future.result()
    summarize(plan)
    for task in canary:
        score = read(root / 'scores' / plan['model_name'] / (task['id'] + '.json'))
        if not score or score['status'] not in ('judged', 'method_failure'):
            raise ValueError('All canary cases must have resolved final outcomes')
    write(root / 'canary_finished.json', {'at': time.time(), 'cases': len(canary), 'canary_ids': plan['canary_ids']})
    if args.canary_only:
        return
    # Native-ID verification is done independently on the saved canary traces before full deployment.
    if plan.get('native_canary_verification_required') and not (root / 'native_canary_verified.json').is_file():
        raise ValueError('Independent native multimodal token verification required before full cohort')
    grouped = [[task for task in tasks if task['benchmark'] == b] for b in plan['benchmarks']]
    remaining = [group[i] for i in range(100) for group in grouped if group[i]['id'] not in set(plan['canary_ids'])]
    with ThreadPoolExecutor(max_workers=plan['judge_workers']) as score_pool:
        score_futures = []
        with ThreadPoolExecutor(max_workers=plan['actor_workers']) as pool:
            futures = {pool.submit(one, task): task for task in remaining}
            for future in as_completed(futures):
                future.result()
                score_futures.append(score_pool.submit(scored, futures[future]))
        for future in as_completed(score_futures):
            future.result()
    data = summarize(plan)
    write(root / 'finished.json', {'at': time.time(), 'summary': data})


if __name__ == '__main__':
    main()
