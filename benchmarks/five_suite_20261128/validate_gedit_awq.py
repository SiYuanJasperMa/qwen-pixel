"""Validate author GEdit Q evaluator on saved output and two negative controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from gedit_awq_runtime import Evaluator, read, sha, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=1)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    base = args.project / 'benchmarks/five_suite_20261128'
    runtime = read(base / 'runtime/gedit_awq_v3/passed.json')
    if runtime['status'] != 'runtime_verified_not_model_loaded':
        raise ValueError('Isolated AWQ runtime not verified')
    tasks = base / 'inputs/gedit_test/tasks.jsonl'
    frozen = read(tasks.parent / 'manifest.json')
    # The final GEdit preparation manifest stores its nine-shard fingerprint,
    # while prior formal scoring binds the task bytes separately.
    expected = '30365e90b5a78fc43a26da08e9b05f636fd3f6a7486cbcef580e830427df42f5'
    if not frozen['assets_complete'] or frozen['verified_shards'] != 9 or frozen['prepared_cases'] != 606:
        raise ValueError('Official GEdit input preparation incomplete')
    if sha(tasks) != expected:
        raise ValueError('Official GEdit input changed')
    rows = [json.loads(line) for line in tasks.read_text().splitlines()]
    # A river can already be in a forest. Use a clearly requested object-color
    # change, selected before any grader output, for an informative no-op test.
    task = next(row for row in rows if row['id'] == 'gedit_en_color_alter_00644e09e285f614bbfae5883328b4df')
    generation = base / 'runs/official_qwen_benchmarks/gedit/Qwen-Image-2.1/cases' / task['id'] / 'result.json'
    saved = read(generation)
    if saved['source_sha256'] != task['source_sha256'] or saved['instruction'] != task['instruction']:
        raise ValueError('Canary editing result differs from the official input')
    output = Path(saved.get('image') or saved.get('execution', {}).get('output'))
    from PIL import Image
    args.out.mkdir(parents=True, exist_ok=True)
    with Image.open(task['image']) as im:
        gray = Image.new('RGB', im.size, (128, 128, 128))
    gray_path = args.out / 'gray.png'
    if not gray_path.exists():
        gray.save(gray_path)
    evaluator = Evaluator(args.project, args.model, args.out)
    outcomes = [evaluator.evaluate(task, output, 'saved_QwenImage'),
                evaluator.evaluate(task, Path(task['image']), 'no_op'),
                evaluator.evaluate(task, gray_path, 'gray')]
    passed = all(r['status'] == 'computed' for r in outcomes) and all(r['SC'] <= 2 for r in outcomes[1:])
    result = {'status': 'passed' if passed else 'failed', 'tasks_sha256': sha(tasks),
              'runtime_identity_sha256': sha(base / 'runtime/gedit_awq_v3/passed.json'),
              'model_ready_sha256': sha(args.out / 'model_ready.json'), 'outcomes': outcomes,
              'editing_model_calls': 0, 'scope': 'Actual weight loading, original SC/PQ protocol and negative controls; no leaderboard calibration or recipe/test tuning',
              'finished': time.time()}
    write(args.out / 'summary.json', result)
    if passed:
        write(args.out / 'passed.json', result)
    else:
        raise ValueError('Official evaluator canary did not pass the format and negative controls')


if __name__ == '__main__':
    main()
