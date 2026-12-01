"""Check an independent API evaluator against every frozen ImgEdit rubric type."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True

SYSTEM = 'You are an impartial visual edit evaluator. Follow the supplied rubric. Return the requested Brief reasoning and exactly three named integer scores, with no markdown or extra score fields.'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--judge-model', default='GLM-5.4')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    source = base / 'official_sources/imgedit_official_metric_sources_v2'
    prompts = read(source / 'prompts.json')
    task_path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
    freeze = read(task_path.parent / 'manifest.json')
    if sha(task_path) != freeze['task_sha256'] or sha(source / 'prompts.json') != freeze['official_rubric_sha256']:
        raise ValueError('Official input or rubric changed')
    tasks = [json.loads(x) for x in task_path.read_text().splitlines()]
    spec = importlib.util.spec_from_file_location('official_score_parser', source / 'step1_get_avgscore.py')
    average = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(average)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from api_probe import native_call
    from collect_formal_progress import generation_root
    identity = {'protocol': 'official_imgedit_rubric_api_' + args.judge_model.lower().replace('.', '').replace('-', '') + '_low_v1',
                'judge_model': args.judge_model, 'tasks_sha256': sha(task_path),
                'rubric_sha256': sha(source / 'prompts.json'), 'system_sha256': hashlib.sha256(SYSTEM.encode()).hexdigest(),
                'input_order': 'official rubric text, source image, edited-image label and original saved output',
                'caller_max_output_tokens': 2048, 'reasoning_effort': 'low',
                'grading_completions_per_case': 1, 'editing_model_calls': 0,
                'scope': 'all-nine-type format and negative-control canary; no recipe/test tuning',
                'comparison_scope': 'official rubric with a declared independent API evaluator; not original GPT-4o leaderboard',
                'script_sha256': sha(Path(__file__))}
    prior = read(args.out / 'identity.json') if (args.out / 'identity.json').exists() else {}
    if prior and prior != identity:
        raise ValueError('Canary identity changed; keep the old evidence')
    write(args.out / 'identity.json', identity)
    selected = {}
    for task in tasks:
        if task['edit_type'] in selected:
            continue
        record_path = generation_root(base, 'imgedit', 'Qwen-Image-2.1') / task['id'] / 'result.json'
        if not record_path.exists():
            continue
        result = read(record_path)
        output = result.get('image') or (result.get('execution') or {}).get('output')
        if output and Path(output).is_file():
            if result.get('source_sha256') != task['source_sha256'] or result.get('instruction') != task['instruction']:
                raise ValueError('Image fixture differs from frozen input')
            selected[task['edit_type']] = (task, Path(output))
    if set(selected) != set(prompts):
        raise ValueError('Missing one of the nine official edit-type controls')
    cases = [(kind, task, output, False) for kind, (task, output) in selected.items()]
    first = tasks[0]
    cases.extend([('no_op', first, Path(first['image']), True),
                  ('gray', first, base / 'runs/imgedit_native_canary_v2/gray.png', True)])

    def one(case):
        name, task, output, negative = case
        source_path = Path(task['image'])
        if sha(source_path) != task['source_sha256']:
            raise ValueError('Canary source changed')
        template = prompts[task['edit_type']].replace('{', '{{').replace('}', '}}').replace('<edit_prompt>', '{instruction}')
        actual = template.format(instruction=task['instruction'])
        binding = {'fixture': name, 'case_id': task['id'], 'edit_type': task['edit_type'],
                   'source_sha256': sha(source_path), 'output_sha256': sha(output),
                   'prompt_sha256': hashlib.sha256(actual.encode()).hexdigest()}
        completed = args.out / 'completed_replies' / (name + '.json')
        if completed.exists():
            saved = read(completed)
            if any(saved.get(k) != v for k, v in binding.items()):
                raise ValueError('Saved canary reply input mismatch')
            raw, metadata = saved['reply'], saved['call_metadata']
        else:
            raw, metadata = native_call(args.judge_model, source_path, task['instruction'],
                max_output_tokens=2048, image_first=False, reasoning_effort='low',
                system_message=SYSTEM, prompt_template=template,
                extra_images=[('The second image is the actual edited result.', output)])
            write(completed, {**binding, 'reply': raw, 'call_metadata': metadata, 'completed_at': time.time()})
        grades = []
        for line in raw.splitlines():
            parts = line.strip().split(': ')
            if len(parts) == 2 and parts[1].isdigit():
                grades.append({'label': parts[0], 'score': int(parts[1])})
        valid = len(grades) == 3 and all(1 <= r['score'] <= 5 for r in grades)
        row = {**binding, 'reply': raw, 'grades': grades,
               'mean_score': average.extract_scores_and_average(raw) if valid else None,
               'format_passed': valid, 'negative_control_passed': valid and (not negative or grades[0]['score'] <= 2)}
        write(args.out / (name + '.json'), row)
        print(json.dumps({'canary': name, 'format_passed': valid, 'negative_control_passed': row['negative_control_passed']}), flush=True)
        return row

    outcomes = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, case) for case in cases]
        for future in as_completed(futures):
            outcomes.append(future.result())
    passed = len(outcomes) == 11 and all(r['negative_control_passed'] for r in outcomes)
    value = {'status': 'passed' if passed else 'failed', 'identity': identity,
             'cases': outcomes, 'finished': time.time()}
    write(args.out / 'summary.json', value)
    if passed:
        write(args.out / 'passed.json', value)
    else:
        raise ValueError('Independent evaluator did not cover the complete rubric and controls')


if __name__ == '__main__':
    main()
