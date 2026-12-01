"""Score saved ImgEdit outputs once with a validated, declared API evaluator."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
from validate_official_api_judge import SYSTEM, read, sha, write
from collect_formal_progress import generation_root, verdict

MODELS = ['Qwen-Image-2.1', 'GPT-6.1-Sol', 'GPT-6.2-Sol',
          'DeepSeek-V4.1-Flash', 'GLM-5.4', 'Qwen3.8-27B', 'Qwen3.5-9B']


def parse_grades(reply, rubric):
    expected = re.findall(r'^([^\n:]+): A number from 1 to 5\.', rubric, re.M)
    grades = []
    for line in reply.splitlines():
        pieces = line.strip().split(': ')
        if len(pieces) == 2 and pieces[1].isdigit():
            grades.append({'label': pieces[0], 'score': int(pieces[1])})
    valid = (len(expected) == 3 and [r['label'] for r in grades] == expected
             and all(1 <= r['score'] <= 5 for r in grades))
    return grades, valid


def binding(task, output, model, protocol):
    source = Path(task['image'])
    if sha(source) != task['source_sha256']:
        raise ValueError('Frozen source bytes changed')
    return {'case_id': task['id'], 'model': model, 'edit_type': task['edit_type'],
            'source_sha256': sha(source), 'output_sha256': sha(output),
            'instruction': task['instruction'], 'protocol': protocol}


def validate_saved(saved, expected):
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('Saved completed evaluator reply has a different input identity')
    if not isinstance(saved.get('reply'), str) or not saved.get('call_metadata'):
        raise ValueError('Saved completed evaluator reply lacks completion evidence')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--canary', type=Path, required=True)
    p.add_argument('--judge-model', default='GLM-5.4')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--models', nargs='+', default=MODELS)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    official = base / 'official_sources/imgedit_official_metric_sources_v2'
    task_path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
    frozen = read(task_path.parent / 'manifest.json')
    prompts = read(official / 'prompts.json')
    canary = read(args.canary / 'passed.json')
    ci = canary['identity']
    protocol = ci['protocol']
    if (canary['status'] != 'passed' or ci['judge_model'] != args.judge_model
            or sha(task_path) != frozen['task_sha256'] or ci['tasks_sha256'] != sha(task_path)
            or ci['rubric_sha256'] != sha(official / 'prompts.json')
            or ci['system_sha256'] != hashlib.sha256(SYSTEM.encode()).hexdigest()):
        raise ValueError('Canary, official inputs or evaluator identity mismatch')
    for row in canary['cases']:
        grades, valid = parse_grades(row['reply'], prompts[row['edit_type']])
        if not valid or (row['fixture'] in ('no_op', 'gray') and grades[0]['score'] > 2):
            raise ValueError('Saved canary does not meet rubric label and negative-control checks')
    tasks = [json.loads(line) for line in task_path.read_text().splitlines()]
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate official case ID')
    if args.limit:
        tasks = tasks[:args.limit]
    identity = {key: ci[key] for key in ['protocol', 'judge_model', 'tasks_sha256',
                'rubric_sha256', 'system_sha256', 'caller_max_output_tokens', 'reasoning_effort',
                'input_order', 'comparison_scope', 'grading_completions_per_case', 'editing_model_calls']}
    identity.update(script_sha256=sha(Path(__file__)), models=args.models,
                    scheduled=len(tasks), full_scheduled=frozen['prepared_cases'] if 'prepared_cases' in frozen else 737,
                    canary_sha256=sha(args.canary / 'passed.json'),
                    scope='official single-turn outputs; no editing repair or repeated completed grading reply',
                    self_judging_model='GLM-5.4' if args.judge_model == 'GLM-5.4' else None,
                    aggregate='official per-case round(mean,2), then per-type round(mean,2); missing criteria not filled')
    old = read(args.out / 'identity.json') if (args.out / 'identity.json').exists() else {}
    if old and old != identity:
        raise ValueError('Keep prior scorer identity; do not mix protocols')
    write(args.out / 'identity.json', identity)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from api_probe import native_call
    spec = importlib.util.spec_from_file_location('official_mean', official / 'step1_get_avgscore.py')
    average = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(average)

    def score(task, model, generation, output):
        template = prompts[task['edit_type']].replace('{', '{{').replace('}', '}}').replace('<edit_prompt>', '{instruction}')
        expected = binding(task, output, model, protocol)
        expected['prompt_sha256'] = hashlib.sha256(template.format(instruction=task['instruction']).encode()).hexdigest()
        completed = args.out / 'completed_replies' / model / (task['id'] + '.json')
        error_path = args.out / 'call_failures' / model / (task['id'] + '.json')
        destination = args.out / 'scores' / model / (task['id'] + '.json')
        saved = read(completed) if completed.exists() else None
        # Reuse exactly the Qwen-Image completion already obtained for the canary.
        if saved is None and model == 'Qwen-Image-2.1':
            control = args.canary / 'completed_replies' / (task['edit_type'] + '.json')
            candidate = read(control)
            if candidate.get('case_id') == task['id']:
                if any(candidate.get(key) != expected[key] for key in ['source_sha256', 'output_sha256', 'prompt_sha256']):
                    raise ValueError('Canary output binding differs')
                saved = {**expected, 'reply': candidate['reply'], 'call_metadata': candidate['call_metadata'],
                         'completed_at': candidate['completed_at'], 'reused_canary_completion': True}
                write(completed, saved)
        if saved is None and error_path.exists():
            # An ambiguous/failed call remains pending; never silently call again.
            row = {**expected, 'status': 'judge_transport_pending'}
            write(destination, row)
            return row
        if saved is None:
            try:
                reply, metadata = native_call(args.judge_model, Path(task['image']), task['instruction'],
                    max_output_tokens=2048, image_first=False, reasoning_effort='low',
                    system_message=SYSTEM, prompt_template=template,
                    extra_images=[('The second image is the actual edited result.', output)])
                saved = {**expected, 'reply': reply, 'call_metadata': metadata, 'completed_at': time.time()}
                write(completed, saved)
            except Exception as exc:
                write(error_path, {**expected, 'error_type': type(exc).__name__, 'error': str(exc)[:800],
                                   'completed_reply_saved': False, 'updated': time.time()})
                row = {**expected, 'status': 'judge_transport_pending'}
                write(destination, row)
                return row
        validate_saved(saved, expected)
        grades, valid = parse_grades(saved['reply'], prompts[task['edit_type']])
        row = {**expected, 'status': 'computed' if valid else 'judge_parse_pending',
               'grades': grades, 'mean_score': average.extract_scores_and_average(saved['reply']) if valid else None,
               'constraint_violation': valid and any(r['score'] > grades[0]['score'] for r in grades[1:]),
               'completed_reply_sha256': sha(completed), 'updated': time.time()}
        write(destination, row)
        print(json.dumps({'model': model, 'case': task['id'], 'status': row['status']}), flush=True)
        return row

    cached = {model: {} for model in args.models}
    for model in args.models:
        for task in tasks:
            path = args.out / 'scores' / model / (task['id'] + '.json')
            if path.exists():
                cached[model][task['id']] = read(path)

    def summarize():
        summary = {'updated': time.time(), **identity, 'benchmark': 'ImgEdit-Bench Basic', 'models': {}}
        for model in args.models:
            rows = list(cached[model].values())
            counts = Counter(r['status'] for r in rows)
            valid = [r for r in rows if r['status'] == 'computed']
            by_type = {}
            for kind in prompts:
                values = [r for r in valid if r['edit_type'] == kind]
                by_type[kind] = {'scheduled': sum(t['edit_type'] == kind for t in tasks), 'computed': len(values),
                                 'mean': round(sum(r['mean_score'] for r in values) / len(values), 2) if values else None}
            full = len(valid) == len(tasks) == 737
            summary['models'][model] = {'scheduled': len(tasks), 'recorded': len(rows), 'computed': len(valid),
                'counts': dict(counts), 'generation_pending': len(tasks) - len(rows),
                'constraint_violations': sum(r.get('constraint_violation', False) for r in valid),
                'mean_score_on_valid_outputs': sum(r['mean_score'] for r in valid) / len(valid) if valid else None,
                'by_type': by_type, 'full_image_score_coverage': full, 'ranking_ready': full,
                'self_judging': model == args.judge_model}
            if full:
                summary['models'][model]['official_type_macro_mean'] = sum(r['mean'] for r in by_type.values()) / len(by_type)
        write(args.out / 'summary.json', summary)
        return summary

    while True:
        pending = []
        for model in args.models:
            root = generation_root(base, 'imgedit', model)
            for task in tasks:
                destination = args.out / 'scores' / model / (task['id'] + '.json')
                old = cached[model].get(task['id'], {})
                if old.get('status') in ['computed', 'judge_parse_pending', 'judge_transport_pending']:
                    continue
                record = root / task['id'] / 'result.json'
                if not record.exists():
                    continue
                generation = read(record)
                if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
                    raise ValueError('Saved editing generation differs from frozen official task')
                output = generation.get('image') or (generation.get('execution') or {}).get('output')
                if output and Path(output).is_file():
                    pending.append((task, model, generation, Path(output)))
                else:
                    status = verdict(task, generation, {}, record.parent)
                    row = {'case_id': task['id'], 'model': model, 'edit_type': task['edit_type'],
                           'status': 'saved_output_missing' if output else status,
                           'source_sha256': task['source_sha256'], 'updated': time.time()}
                    write(destination, row)
                    cached[model][task['id']] = row
        summarize()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(score, *case) for case in pending]
            for index, future in enumerate(as_completed(futures), 1):
                row = future.result()
                cached[row['model']][row['case_id']] = row
                if index % 25 == 0:
                    summarize()
        summary = summarize()
        print(json.dumps({'updated': summary['updated'], 'computed': {m: r['computed'] for m, r in summary['models'].items()}}), flush=True)
        if args.once:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
