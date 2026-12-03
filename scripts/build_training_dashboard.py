"""Build a compact, artifact-backed training dashboard without model calls."""
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ.get('QWEN_PIXEL_PROJECT', Path(__file__).resolve().parents[1]))
BASE = ROOT / 'benchmarks/five_suite_20261128'
OUT = Path(os.environ.get('QWEN_PIXEL_DASHBOARD_OUTPUT', BASE / 'web_training_dashboard_v1'))
sys.path.insert(0, str(ROOT / 'scripts'))
_collector_spec = importlib.util.spec_from_file_location('collect_dashboard_experiments',
    Path(__file__).with_name('collect_dashboard_experiments.py'))
experiments = importlib.util.module_from_spec(_collector_spec)
_collector_spec.loader.exec_module(experiments)
import collect_formal_progress as formal


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {} if default is None else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def build(refresh_formal=True):
    OUT.mkdir(parents=True, exist_ok=True)
    seed = read(BASE / 'web_dashboard/progress.json')
    cached = read(BASE / 'runs/formal_dashboard_cache_v1.json')
    seeded = seed.get('official_suite_results', {})
    if seeded.get('updated', 0) > cached.get('updated', 0):
        cached = seeded
    if refresh_formal and time.time() - cached.get('updated', 0) > 900:
        cached = formal.collect(BASE)
    write(BASE / 'runs/formal_dashboard_cache_v1.json', cached)
    state = dict(seed)
    state['official_suite_results'] = cached
    state['evaluation_updated'] = cached.get('updated')
    state['experiments'] = experiments.collect()
    state['gpu'] = read(BASE / 'runs/current_gpu_evidence.json')
    pointer = read(BASE / 'runs/current_next_training_snapshot.json')
    manifest = read(BASE / pointer['manifest_path'])
    receipt = read(BASE / pointer['readback_path'])
    if (receipt.get('status') != 'passed' or receipt.get('train_sha256') != pointer['train_sha256']
            or manifest.get('train_sha256') != pointer['train_sha256']):
        raise ValueError('Current training inventory is not verified')
    state['next_frozen_training_rows'] = manifest['training_rows']
    state['frozen_training_rows'] = manifest['base_training_rows']
    versions = [BASE / name for name in ['sft_production_v1', 'sft_production_v4',
                'sft_production_v4_gpt61_parallel_v1', 'sft_production_v4_gpt61_authenticated_v3']]
    versions += sorted(BASE.glob('sft_production_v4_gpt61_batch128_v*'))
    rows, statuses = {}, []
    attempts = 0
    for directory in versions:
        status = read(directory / 'status.json')
        if status and directory.name != 'sft_production_v4_gpt61_parallel_v1':
            attempts += status.get('attempted_responses', 0)
            statuses.append(status)
        path = directory / 'sft_candidates.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[(row['meta']['task_id'], row['meta']['mode'])] = row
    latest = max(statuses, key=lambda value: value.get('updated', 0))
    modes = collections.Counter(row['meta']['mode'] for row in rows.values())
    state['production_updated'] = latest['updated']
    state['production'] = {'rows': len(rows), 'rft': modes['rft'], 'ti': modes['ti'],
        'attempts': attempts, 'final_qualified': manifest['fresh_qualified_rows'],
        'workers': latest['workers'], 'inflight': latest.get('inflight_tasks', 0),
        'state': latest['state'], 'active': latest['state'] == 'running',
        'fresh_counters': time.time() - latest['updated'] < 600}
    state['updated'] = dt.datetime.now(dt.timezone.utc).isoformat()
    progress_files = list((BASE / 'runs').glob('progress_cycle*.json'))
    latest_progress = read(max(progress_files, key=lambda path: path.stat().st_mtime)) if progress_files else {}
    state['formal_rl_updates'] = latest_progress.get('formal_rl_updates')
    state['refresh_interval_seconds'] = 300
    state['formal_refresh_interval_seconds'] = 900
    # Keep official graders separate from the common four-dimension evaluation.
    for key, folder in [('gedit_awq_metrics', 'gedit_awq_metrics_v1'),
                        ('emu_paper_metrics', 'emu_paper_metrics_v1')]:
        newer = read(BASE / 'runs' / folder / 'summary.json')
        if newer.get('updated', 0) > state.get(key, {}).get('updated', 0):
            state[key] = newer
    encoded = json.dumps(state, ensure_ascii=False).replace('<', '\\u003c')
    if any(marker in encoded for marker in ['/mnt/bn/', 'ghp_', 'hf_']):
        raise ValueError('Private material in public dashboard')
    page = Path(__file__).with_name('training_dashboard.html').read_text().replace('__STATE__', encoded)
    (OUT / 'index.html').write_text(page)
    write(OUT / 'progress.json', state)
    write(OUT / 'history.json', state.get('history', []))
    (OUT / 'README.md').write_text('---\ntitle: Qwen Pixel-Edit · Live Research\nemoji: 🟩\ncolorFrom: green\ncolorTo: blue\nsdk: static\npinned: false\n---\n\nTraining, validation, RL and benchmark progress.\n')
    # Existing published examples remain available; no new editing is performed.
    return OUT, set()
