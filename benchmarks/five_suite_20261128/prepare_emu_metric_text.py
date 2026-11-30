"""Bind official Emu test captions to frozen inputs, without editing model calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure
    configure()
    sys.path.insert(0, str(base / 'runtime/metric_text_site'))
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer
    from metric_vendor.openai_simple_tokenizer import SimpleTokenizer

    revision = 'b31936a0b6c267e87d373014034cd8fb44ced2fb'
    manifest_file = base / 'raw_benchmarks/manifest.json'
    manifest = json.loads(manifest_file.read_text())
    shards = [r for r in manifest['files'] if r['suite'] == 'emu_edit']
    if len(shards) != 3 or any(r['revision'] != revision or
            not r['filename'].startswith('data/test-') for r in shards):
        raise ValueError('Expected the three pinned official test shards')
    official = {}
    for item in sorted(shards, key=lambda r: r['filename']):
        path = Path(item['path'])
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Official Emu shard changed: ' + item['filename'])
        columns = ['instruction', 'task', 'split', 'idx', 'hash', 'input_caption', 'output_caption']
        for row in pq.read_table(path, columns=columns).to_pylist():
            case_id = 'emu_test_' + str(row['idx'])
            if row['split'] != 'test' or case_id in official:
                raise ValueError('Non-test or duplicate official Emu case')
            official[case_id] = row

    text_assets = base / 'training_assets/magicbrush_clip_text_v1'
    text_validation = json.loads((text_assets / 'validation.json').read_text())
    bpe = text_assets / 'bpe_simple_vocab_16e6.txt.gz'
    if text_validation['status'] != 'passed' or sha(bpe) != text_validation['original_bpe_sha256']:
        raise ValueError('Original CLIP tokenizer reference is not verified')
    tokenizer = SimpleTokenizer(str(bpe))
    assets = json.loads((base / 'training_assets/metric_models/verified_manifest.json').read_text())
    clip = next(r for r in assets['models'] if r['repo'] == 'openai/clip-vit-base-patch32')
    folder = Path(clip['folder'])
    if tokenizer.encoder != json.loads((folder / 'vocab.json').read_text()):
        raise ValueError('Tokenizer vocabulary differs from the frozen CLIP weights')
    hf = CLIPTokenizer.from_pretrained(folder, local_files_only=True)
    tasks_file = base / 'inputs/emu_edit_test/tasks.jsonl'
    tasks = [json.loads(line) for line in tasks_file.read_text().splitlines()]
    if len(tasks) != 3589 or set(official) != {t['id'] for t in tasks}:
        raise ValueError('Incomplete official test/task binding')
    rows, empty, long, hf_differences = [], [], [], []
    for task in tasks:
        raw = official[task['id']]
        if task['official_revision'] != revision or task['instruction'] != raw['instruction'] or \
                task['source_group'] != 'emu_source/' + raw['hash'] or task['edit_type'] != raw['task']:
            raise ValueError('Frozen input differs from official row: ' + task['id'])
        if sha(task['image']) != task['source_sha256']:
            raise ValueError('Frozen source bytes changed: ' + task['id'])
        entry = {'case_id': task['id'], 'source_sha256': task['source_sha256'],
                 'source_group': task['source_group'], 'official_hash': raw['hash']}
        for key in ['input_caption', 'output_caption']:
            caption = raw[key]
            if not isinstance(caption, str):
                raise ValueError('Caption is not a string')
            ids = tokenizer.encode(caption)
            hf_ids = hf.encode(caption, add_special_tokens=False)
            if ids != hf_ids:
                hf_differences.append({'case_id': task['id'], 'caption': key,
                                       'original_token_ids': ids, 'hf_token_ids': hf_ids})
            sequence = [49406, *ids, 49407]
            if len(sequence) > 77:
                long.append({'case_id': task['id'], 'caption': key, 'tokens': len(sequence)})
            if not caption.strip():
                empty.append({'case_id': task['id'], 'caption': key})
            entry[key] = caption
            entry[key + '_token_ids'] = sequence
        rows.append(entry)
    if long:
        raise ValueError('Official captions exceed CLIP context; do not silently truncate: ' + str(long[:10]))
    out = base / 'training_assets/emu_metric_text_v1'
    out.mkdir(parents=True, exist_ok=True)
    captions_file = out / 'captions.jsonl'
    content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    if captions_file.exists() and captions_file.read_text() != content:
        raise ValueError('Preserve existing frozen captions on identity change')
    captions_file.write_text(content)
    result = {'status': 'passed', 'updated': time.time(), 'cases': len(rows),
              'protocol': 'emu_official_test_caption_binding_v1', 'dataset_revision': revision,
              'tasks_sha256': sha(tasks_file), 'captions_sha256': sha(captions_file),
              'shards': [{k: r[k] for k in ['filename', 'bytes', 'sha256']} for r in shards],
              'original_bpe_sha256': sha(bpe), 'clip_model_revision': clip['revision'],
              'paper_sha256': sha(base / 'official_sources/emu_edit.pdf'),
              'empty_captions': empty, 'overflow_captions': long,
              'hf_compatibility_differences': hf_differences,
              'tokenizer_policy': 'pinned original OpenAI SimpleTokenizer and exact checkpoint vocabulary; HF alternate token IDs are recorded, never substituted',
              'caption_policy': 'official input/output captions unchanged; evaluation only; no target image',
              'script_sha256': sha(Path(__file__))}
    (out / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
