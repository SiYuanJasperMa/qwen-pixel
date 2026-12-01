"""Compute author GEdit Q metrics on saved outputs with two distinct single replies."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
from gedit_awq_runtime import Evaluator, read, sha, write
from collect_formal_progress import generation_root, verdict

MODELS = ['Qwen-Image-2.1', 'GPT-6.1-Sol', 'GPT-6.2-Sol', 'DeepSeek-V4.1-Flash',
          'GLM-5.4', 'Qwen3.8-27B', 'Qwen3.5-9B']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--canary', type=Path, required=True)
    p.add_argument('--models', nargs='+', default=MODELS)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    base = args.project / 'benchmarks/five_suite_20261128'
    canary = read(args.canary / 'passed.json')
    if canary['status'] != 'passed' or canary['editing_model_calls'] != 0:
        raise ValueError('Official native evaluator canary did not pass')
    path = base / 'inputs/gedit_test/tasks.jsonl'
    if sha(path) != canary['tasks_sha256']:
        raise ValueError('Formal GEdit task set differs from the canary')
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    evaluator = Evaluator(args.project, args.model, args.out)
    original = read(args.canary / 'identity.json')
    if evaluator.identity != original:
        raise ValueError('Full evaluator code, model, prompts or numerical parameters differ from canary')
    cache = {model: {} for model in args.models}
    for model in args.models:
        for task in tasks:
            destination = args.out / 'scores' / model / (task['id'] + '.json')
            if destination.exists():
                cache[model][task['id']] = read(destination)

    def summary():
        value = {'updated': time.time(), 'protocol': evaluator.identity['protocol'],
                 'tasks_sha256': sha(path), 'scheduled': len(tasks), 'source_groups': 604,
                 'comparison_scope': evaluator.identity['comparison_scope'],
                 'editing_model_calls': 0, 'grade_queries_per_output': ['SC', 'PQ'], 'models': {}}
        for model, records in cache.items():
            rows = list(records.values())
            valid = [r for r in rows if r['status'] == 'computed']
            counts = Counter(r['status'] for r in rows)
            value['models'][model] = {'scheduled': len(tasks), 'computed': len(valid), 'counts': dict(counts),
                'not_yet_observed': len(tasks) - len(rows),
                'means_on_valid_outputs': {k: sum(r[k] for r in valid) / len(valid) if valid else None
                                          for k in ['SC', 'PQ', 'overall']},
                'complete_image_score_coverage': len(valid) == len(tasks)}
        write(args.out / 'summary.json', value)

    while True:
        for model in args.models:
            root = generation_root(base, 'gedit', model)
            for task in tasks:
                prior = cache[model].get(task['id'], {})
                if prior.get('status') in ('computed', 'judge_parse_pending'):
                    continue
                record = root / task['id'] / 'result.json'
                if not record.exists():
                    continue
                generation = read(record)
                if generation['source_sha256'] != task['source_sha256'] or generation['instruction'] != task['instruction']:
                    raise ValueError('Saved GEdit generation differs from the original input')
                output = generation.get('image') or generation.get('execution', {}).get('output')
                label = model + '__' + task['id']
                if output and Path(output).is_file():
                    fixture = canary['outcomes'][0]
                    if model == 'Qwen-Image-2.1' and task['id'] == fixture['case_id']:
                        for kind in ['SC', 'PQ']:
                            target = args.out / 'completed_replies' / (label + '_' + kind + '.json')
                            if not target.exists():
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(args.canary / 'completed_replies' / ('saved_QwenImage_' + kind + '.json'), target)
                    row = evaluator.evaluate(task, Path(output), label)
                else:
                    row = {'case_id': task['id'], 'source_sha256': task['source_sha256'],
                           'status': 'saved_output_missing' if output else verdict(task, generation, {}, record.parent)}
                row['generation_model'] = model
                write(args.out / 'scores' / model / (task['id'] + '.json'), row)
                cache[model][task['id']] = row
                if len(cache[model]) % 10 == 0:
                    summary()
            summary()
        if args.once:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
