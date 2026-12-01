"""Verify real local ImgEdit-Judge loading and no-op/corruption controls."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'validation.json').exists():
        raise ValueError('Prior canary evidence exists; inspect before repeating')
    base = args.project / 'benchmarks/five_suite_20261128'
    from imgedit_judge_runtime import load, evaluate, sha
    result = {'status': 'started', 'started': time.time(), 'scope': 'runtime/metric controls, no editing-model calls or recipe selection'}
    save(args.out / 'validation.json', result)
    try:
        model, processor, prompts, average, type_average, identity = load(base, args.device)
        save(args.out / 'model_ready.json', identity)
        print(json.dumps({'IMGEDIT_JUDGE_MODEL_LOADED': identity}), flush=True)
        tasks_path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
        freeze = json.loads((tasks_path.parent / 'manifest.json').read_text())
        if sha(tasks_path) != freeze['task_sha256']:
            raise ValueError('Frozen benchmark tasks changed')
        task = json.loads(tasks_path.read_text().splitlines()[0])
        if sha(Path(task['image'])) != task['source_sha256']:
            raise ValueError('Frozen canary source changed')
        from PIL import Image
        source = Path(task['image'])
        with Image.open(source) as image:
            Image.new('RGB', image.size, (127, 127, 127)).save(args.out / 'gray.png')
        tests = {}
        for name, output in [('no_op', source), ('gray', args.out / 'gray.png')]:
            row = evaluate(model, processor, prompts, average, source, output, task)
            save(args.out / (name + '.json'), row)
            if row['status'] != 'computed' or row['grades'][0]['score'] > 2:
                raise ValueError('Official judge did not reject the ' + name + ' control')
            tests[name] = row
            print(json.dumps({'control': name, 'result': row}), flush=True)
        result.update(status='passed', identity=identity, tests=tests, finished=time.time())
        save(args.out / 'passed.json', result)
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200], finished=time.time())
        save(args.out / 'validation.json', result)
        raise
    save(args.out / 'validation.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
