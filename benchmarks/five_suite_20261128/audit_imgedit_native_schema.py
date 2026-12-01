"""Audit completed grading replies without re-querying or inventing missing grades."""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    metric_root = base / 'runs/imgedit_native_metrics_v1'
    identity = read(metric_root / 'identity.json')
    source = base / 'official_sources/imgedit_official_metric_sources_v2'
    if sha(source / 'step1_get_avgscore.py') != identity['official_average_sha256']:
        raise ValueError('Official reference parser changed')
    spec = importlib.util.spec_from_file_location('imgedit_original_average', source / 'step1_get_avgscore.py')
    average = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(average)
    tasks_path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
    if sha(tasks_path) != identity['tasks_sha256']:
        raise ValueError('Frozen task identity changed')
    tasks = {r['id']: r for r in map(json.loads, tasks_path.read_text().splitlines())}
    prompts = read(source / 'prompts.json')
    report = {'status': 'passed', 'checked': time.time(), 'scheduled': 737,
              'editing_model_calls': 0, 'grading_model_calls': 0,
              'protocol': identity['protocol'], 'tasks_sha256': identity['tasks_sha256'],
              'scope': 'offline schema audit of completed replies; missing criterion not imputed',
              'original_parser_policy': 'original implementation averages every pure-integer score line; this does not guarantee all three requested criteria',
              'models': {}}
    for folder in sorted((metric_root / 'completed_replies').iterdir()):
        if not folder.is_dir():
            continue
        entries = []
        for path in folder.glob('*.json'):
            row = read(path)
            task = tasks[row['case_id']]
            if row['source_sha256'] != task['source_sha256']:
                raise ValueError('Completed reply source differs')
            prompt = prompts[task['edit_type']].replace('<edit_prompt>', task['instruction'])
            if hashlib.sha256(prompt.encode()).hexdigest() != row['prompt_sha256']:
                raise ValueError('Completed reply prompt differs')
            numbers = []
            for line in row['reply'].splitlines():
                parts = line.strip().split(': ')
                if len(parts) == 2 and parts[1].isdigit():
                    numbers.append(int(parts[1]))
            value = average.extract_scores_and_average(row['reply'])
            valid = bool(numbers) and all(1 <= n <= 5 for n in numbers)
            entries.append({'case_id': task['id'], 'type': task['edit_type'],
                            'original_parser_score': value if valid else None,
                            'returned_numeric_fields': len(numbers), 'complete_three_field_format': len(numbers) == 3 and valid,
                            'two_scores_plus_boolean': 'Objects match:' in row['reply'] and len(numbers) == 2,
                            'reply_sha256': sha(path)})
        per_type = {}
        for kind in sorted({t['edit_type'] for t in tasks.values()}):
            selected = [r for r in entries if r['type'] == kind]
            parsed = [r for r in selected if r['original_parser_score'] is not None]
            per_type[kind] = {'scheduled': sum(t['edit_type'] == kind for t in tasks.values()),
                              'completed_replies': len(selected), 'original_parser_readable': len(parsed),
                              'complete_three_field_format': sum(r['complete_three_field_format'] for r in selected),
                              'numeric_field_counts': dict(collections.Counter(r['returned_numeric_fields'] for r in selected)),
                              'two_scores_plus_boolean': sum(r['two_scores_plus_boolean'] for r in selected),
                              'mean_returned_score_diagnostic': sum(r['original_parser_score'] for r in parsed) / len(parsed) if parsed else None}
        report['models'][folder.name] = {'completed_replies': len(entries), 'types': per_type}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.out)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
