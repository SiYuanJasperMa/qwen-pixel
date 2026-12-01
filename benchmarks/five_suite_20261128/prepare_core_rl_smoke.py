"""Freeze bounded engineering-smoke tasks from qualified training supervision only."""
import argparse
import hashlib
import json
from pathlib import Path

IDS = ['ultraedit_325__rft_luna_growth1__export_1dff3f3c50841640',
       'anyedit_s200_481__rft_terra_growth1__export_84c5ad7386c87342',
       'maskedit_en_s4_101__rft_gpt61_growth1__export_f67ba614d68bb3cf',
       'ultraedit_1769__rft_gpt61_growth1__export_b4d94363419677a6']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    train = base / 'sft_curve_data_v2/train.jsonl'
    frozen = json.loads(train.with_name('manifest.json').read_text())
    if not frozen['final_frozen'] or not frozen['all_tests_protected'] or sha(train) != frozen['train_sha256']:
        raise ValueError('Qualified training supervision is not frozen or protected')
    rows = {r['id']: r for r in map(json.loads, train.read_text().splitlines())}
    tasks = []
    for name in IDS:
        row = rows[name]
        meta = row['meta']
        image = Path(row['image'])
        if meta['split'] != 'train' or meta['mode'] != 'rft' or not meta['final_qualified']:
            raise ValueError('Smoke source is not a qualified source-only training row')
        if not image.resolve().is_relative_to(args.project.resolve()) or sha(image) != meta['source_sha256']:
            raise ValueError('Frozen training image differs or is outside the critic workspace')
        tasks.append({'id': name, 'image': str(image), 'instruction': meta['original_instruction'],
                      'split': 'train', 'source_sha256': meta['source_sha256'],
                      'parent_train_sha256': frozen['train_sha256'], 'dataset': meta['dataset']})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'tasks.jsonl'
    if path.exists():
        raise ValueError('Smoke task set exists; preserve it instead of overwriting')
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in tasks))
    value = {'purpose': 'engineering smoke only, not formal RL start selection or validation/test optimization',
             'parent_training_sha256': frozen['train_sha256'], 'task_sha256': sha(path),
             'cases': len(tasks), 'case_ids': IDS,
             'selection': 'Fixed qualified training examples with short teacher programs; no validation/test scores inspected',
             'teacher_answers_in_model_input': False}
    (args.out / 'manifest.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value), flush=True)


if __name__ == '__main__':
    main()
