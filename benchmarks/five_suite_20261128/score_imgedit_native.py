"""Score saved single-turn images with the official local ImgEdit Judge."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--canary', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    from imgedit_judge_runtime import load, evaluate, sha
    from collect_formal_progress import generation_root, MODELS
    base = args.project / 'benchmarks/five_suite_20261128'
    canary = read(args.canary / 'passed.json')
    if canary.get('status') != 'passed' or any(m not in MODELS for m in args.models):
        raise ValueError('Official judge controls must pass and formal model names must be used')
    model, processor, prompts, average, type_average, runtime = load(base, args.device)
    if runtime != canary['identity']:
        raise ValueError('Judge weights, libraries or numerical settings differ from canary')
    tasks_path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
    freeze = read(tasks_path.parent / 'manifest.json')
    if sha(tasks_path) != freeze['task_sha256']:
        raise ValueError('Frozen ImgEdit tasks changed')
    tasks = [json.loads(x) for x in tasks_path.read_text().splitlines()]
    if len(tasks) != 737 or len({r['id'] for r in tasks}) != 737:
        raise ValueError('Incomplete unique ImgEdit test denominator')
    identity = {**runtime, 'benchmark': 'ImgEdit-Bench Basic single-turn', 'scheduled': 737,
                'tasks_sha256': sha(tasks_path), 'scorer_sha256': sha(Path(__file__)),
                'response_persistence': 'completed local grading reply saved before parsing; original generate arguments and returned tensors preserved',
                'overall_scope': 'conditional case-weighted diagnostic mean; original nine per-type averages reported separately',
                'editing_model_calls': 0, 'no_repair_or_output_regeneration': True}
    previous = read(args.out / 'identity.json')
    if previous and previous != identity:
        raise ValueError('Preserve old metric namespace when identity changes')
    write(args.out / 'identity.json', identity)
    print(json.dumps({'IMGEDIT_NATIVE_MODELS_READY': identity}), flush=True)
    identity_sha = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
    current_call = None
    original_generate = model.generate

    def durable_generate(*call_args, **kwargs):
        output = original_generate(*call_args, **kwargs)
        if current_call is None:
            raise ValueError('No declared grading case for reply persistence')
        sequences = output.sequences if hasattr(output, 'sequences') else output
        tokens = sequences[0, kwargs['input_ids'].shape[1]:]
        value = {**current_call['binding'], 'reply': processor.tokenizer.decode(tokens, skip_special_tokens=True),
                 'input_tokens': int(kwargs['input_ids'].shape[1]), 'output_tokens': int(tokens.numel()),
                 'completed_at': time.time()}
        write(current_call['path'], value)
        return output
    model.generate = durable_generate

    def parse_saved(reply):
        grades = []
        for line in reply.splitlines():
            parts = line.strip().split(': ')
            if len(parts) == 2 and parts[1].isdigit():
                grades.append({'label': parts[0], 'score': int(parts[1])})
        valid = len(grades) == 3 and all(1 <= r['score'] <= 5 for r in grades)
        mean = average.extract_scores_and_average(reply) if valid else None
        return {'status': 'computed' if mean is not None else 'judge_parse_pending',
                'grades': grades, 'mean_score': mean,
                'second_third_exceed_first': valid and any(r['score'] > grades[0]['score'] for r in grades[1:])}

    def summary():
        result = {'updated': time.time(), **identity, 'models': {}}
        meta = {t['id']: {'edit_type': t['edit_type']} for t in tasks}
        for name in args.models:
            rows = [read(p) for p in (args.out / name).glob('*.json')]
            valid = [r for r in rows if r.get('status') == 'computed']
            entry = {'recorded': len(rows), 'computed': len(valid), 'scheduled': 737,
                     'output_unavailable': sum(r.get('status') == 'output_unavailable' for r in rows),
                     'metric_pending': sum(r.get('status') not in ('computed', 'output_unavailable') for r in rows),
                     'unrecorded': 737 - len(rows), 'all_outputs_computed': len(valid) == 737,
                     'mean_score_on_valid_outputs': sum(r['mean_score'] for r in valid) / len(valid) if valid else None,
                     'criterion_means': [sum(r['grades'][i]['score'] for r in valid) / len(valid) if valid else None for i in range(3)],
                     'constraint_violations': sum(r['second_third_exceed_first'] for r in valid),
                     'type_means': type_average.compute_edit_type_averages({r['case_id']: r['mean_score'] for r in valid}, meta)}
            result['models'][name] = entry
        write(args.out / 'summary.json', result)
        return result

    while True:
        for name in args.models:
            for number, task in enumerate(tasks[:args.limit] if args.limit else tasks):
                dest = args.out / name / (task['id'] + '.json')
                if read(dest).get('status') == 'computed':
                    continue
                generation = read(generation_root(base, 'imgedit', name) / task['id'] / 'result.json')
                if not generation:
                    continue
                row = {'case_id': task['id'], 'model': name, 'edit_type': task['edit_type'],
                       'source_group': task['source_group'], 'source_sha256': task['source_sha256'], 'updated': time.time()}
                try:
                    if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
                        raise ValueError('Generation differs from frozen input')
                    output = generation.get('image') or (generation.get('execution') or {}).get('output')
                    if not output or not Path(output).is_file():
                        row['status'] = 'output_unavailable'
                    else:
                        source = Path(task['image'])
                        if sha(source) != task['source_sha256']:
                            raise ValueError('Frozen source changed')
                        binding = {'case_id': task['id'], 'source_sha256': task['source_sha256'],
                                   'output_sha256': sha(Path(output)), 'judge_identity_sha256': identity_sha,
                                   'prompt_sha256': hashlib.sha256(prompts[task['edit_type']].replace('<edit_prompt>', task['instruction']).encode()).hexdigest()}
                        response = args.out / 'completed_replies' / name / (task['id'] + '.json')
                        saved = read(response)
                        if saved:
                            if any(saved.get(k) != v for k, v in binding.items()):
                                raise ValueError('Saved grading reply belongs to different inputs or judge')
                            row.update(parse_saved(saved['reply']), output_sha256=binding['output_sha256'],
                                       grading_reply_sha256=sha(response), reused_completed_reply=True)
                        else:
                            current_call = {'path': response, 'binding': binding}
                            value = evaluate(model, processor, prompts, average, source, Path(output), task)
                            current_call = None
                            if value['source_sha256'] != binding['source_sha256'] or value['output_sha256'] != binding['output_sha256']:
                                raise ValueError('Images changed during grading')
                            row.update(value, grading_reply_sha256=sha(response), reused_completed_reply=False)
                except Exception as exc:
                    current_call = None
                    row.update(status='metric_pending', error_type=type(exc).__name__, error=str(exc)[:600])
                write(dest, row)
                if number % 100 == 99:
                    summary()
            print(json.dumps(summary()), flush=True)
        if args.once:
            break
        time.sleep(600)


if __name__ == '__main__':
    main()
