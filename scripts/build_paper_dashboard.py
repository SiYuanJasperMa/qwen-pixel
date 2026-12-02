"""Build the current image-editing dashboard on LF3, with public metrics only."""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageOps
import importlib
import collect_dashboard_experiments as experiment_module
import collect_formal_progress as formal_module
importlib.reload(formal_module)
collect_formal_progress = formal_module.collect
importlib.reload(experiment_module)
collect_experiments = experiment_module.collect
render_experiments = experiment_module.render

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'benchmarks/five_suite_20261128'
OUT = BASE / 'web_dashboard'
TEMPLATE = ROOT / 'scripts/paper_dashboard.html'
MODELS = ['Qwen-Image-2.1', 'GPT-6.2-Sol', 'GPT-6.1-Sol',
          'DeepSeek-V4.1-Flash', 'GLM-5.4', 'Qwen3.8-27B', 'Qwen3.5-9B']


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if default is None else default


def write(path, content):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(content)
    os.replace(temp, path)


def thumbnail(path):
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    key = hashlib.sha256(f'{path}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()[:20]
    destination = OUT / 'paper_assets' / key[:2] / f'{key}.jpg'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                white = Image.new('RGBA', rgba.size, 'white')
                image = Image.alpha_composite(white, rgba).convert('RGB')
            else:
                image = image.convert('RGB')
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            image.save(destination, quality=85, optimize=True)
    return destination.relative_to(OUT).as_posix()


def output_path(record):
    return record.get('image') or (record.get('execution') or {}).get('output')


def build():
    (OUT / 'assets').mkdir(parents=True, exist_ok=True)
    production = BASE / 'sft_production_v1'
    status = read(production / 'status.json')
    growth = BASE / 'sft_production_v4'
    growth_status = read(growth / 'status.json')
    failed_parallel_growth = BASE / 'sft_production_v4_gpt61_parallel_v1'
    authenticated_growth = BASE / 'sft_production_v4_gpt61_authenticated_v3'
    batch128_versions = [directory for directory in BASE.glob('sft_production_v4_gpt61_batch128_v*')
                         if directory.is_dir() and (directory / 'status.json').is_file()]
    batch128_growth = (max(batch128_versions, key=lambda directory: read(directory / 'status.json').get('updated', 0))
                       if batch128_versions else BASE / 'sft_production_v4_gpt61_batch128_v4')
    batch128_lifecycle = 'data_production_v4_gpt61_batch128_' + batch128_growth.name.rsplit('_', 1)[-1] + '.json'
    parallel_growth = (batch128_growth if (batch128_growth / 'status.json').exists()
                       else authenticated_growth if authenticated_growth.exists() else failed_parallel_growth)
    parallel_status = read(parallel_growth / 'status.json')
    if (parallel_growth == failed_parallel_growth
            and read(BASE / 'runs/data_gpt61_portable_failure_readback_cycle16.json').get('api_requests_sent') == 0):
        parallel_status = {}
    parallel_lifecycle_name = (batch128_lifecycle
                               if parallel_growth == batch128_growth
                               else 'data_production_v4_gpt61_authenticated_growth_v3.json'
                               if (BASE / 'runs/data_production_v4_gpt61_authenticated_growth_v3.json').exists()
                               else 'data_production_v4_gpt61_authenticated_canary_v3.json'
                               if authenticated_growth.exists()
                               else 'data_production_v4_gpt61_portable_v2.json'
                               if (BASE / 'runs/data_production_v4_gpt61_portable_v2.json').exists()
                               else 'data_production_v4_gpt61_parallel_v1.json')
    lifecycle_name = 'data_recovery_20261129.json'
    growth_runs = [(growth_status, 'data_production_v4_growth64_v1.json'),
                   (parallel_status, parallel_lifecycle_name)]
    growth_runs.extend((read(directory / 'status.json'),
                        'data_production_v4_gpt61_batch128_' + directory.name.rsplit('_', 1)[-1] + '.json')
                       for directory in batch128_versions if directory != parallel_growth)
    if parallel_growth != authenticated_growth:
        growth_runs.append((read(authenticated_growth / 'status.json'),
                            'data_production_v4_gpt61_authenticated_growth_v3.json'))
    growth_runs = [(s, name) for s, name in growth_runs if s]
    if growth_runs:
        newest, lifecycle_name = max(growth_runs, key=lambda item: item[0].get('updated', 0))
        status = {**newest,
                  'attempted_responses': status.get('attempted_responses', 0) + sum(s.get('attempted_responses', 0) for s, _ in growth_runs),
                  'workers': sum(s.get('workers', 0) for s, name in growth_runs
                                 if read(BASE / 'runs' / name).get('status') in ['starting', 'running'])}
    rows = []
    for directory in [production, growth, failed_parallel_growth, authenticated_growth, *batch128_versions]:
        candidates = directory / 'sft_candidates.jsonl'
        if not candidates.exists():
            continue
        for line in candidates.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A concurrent append may leave just the last line incomplete.
                continue
    rows = list({(r['meta']['task_id'], r['meta']['mode']): r for r in rows}.values())
    teachers, sources = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for row in rows:
        meta = row['meta']
        teachers[meta['teacher']][meta['mode']] += 1
        sources[meta['dataset']][meta['mode']] += 1
    counts = collections.Counter(r['meta']['mode'] for r in rows)
    now = dt.datetime.now(dt.timezone.utc)
    previous = read(BASE / 'progress_audit_20261130.json')
    recovery = read(BASE / 'storage_recovery_report_20261129.json')
    history = read(OUT / 'history.json', [])
    anchors = [(recovery.get('production_status', {}).get('updated'), recovery.get('candidate_rows')),
               (previous.get('data_status', {}).get('updated'), previous.get('candidates', {}).get('rows')),
               (status.get('updated'), len(rows))]
    history.extend({'time': stamp, 'rows': count} for stamp, count in anchors if stamp and count is not None)
    history = sorted({r['time']: r for r in history}.values(), key=lambda r: r['time'])[-500:]
    write(OUT / 'history.json', json.dumps(history))
    lifecycle = read(BASE / 'runs' / lifecycle_name)
    pid = lifecycle.get('child_pid')
    alive = None
    if pid:
        try:
            command = Path(f'/proc/{pid}/cmdline').read_bytes()
            alive = b'produce_paper_data.py' in command or b'produce_paper_data_v4.py' in command
        except (FileNotFoundError, PermissionError):
            pass
    if lifecycle_name == parallel_lifecycle_name and parallel_status:
        # The producer PID belongs to the H20 pod, not this publisher's host.
        # Only a recent direct pod process readback can validate it here.
        remote = read(BASE / 'runs' / ('data_gpt61_batch128_live_readback.json'
                                     if parallel_growth == batch128_growth else 'data_gpt61_parallel_live_readback.json'))
        alive = (True if remote.get('producer_pid') == pid
                 and remote.get('command_sha256') == lifecycle.get('command_sha256')
                 and remote.get('process_identity_verified') is True
                 and now.timestamp() - remote.get('checked_utc', 0) < 600 else None)
    fresh = now.timestamp() - status.get('updated', 0) < 600
    active = alive is True and fresh and status.get('state') == 'running'
    state = {'updated': now.isoformat(), 'production_updated': status.get('updated'),
             'production': {'rows': len(rows), 'rft': counts['rft'], 'ti': counts['ti'],
                            'attempts': status.get('attempted_responses', 0),
                            'final_qualified': status.get('final_qualified_rows', 0),
                            'workers': status.get('workers', 0), 'active': active,
                            'process_verified': alive, 'fresh_counters': fresh},
             'teachers': {k: dict(v) for k, v in teachers.items()},
             'sources': {k: dict(v) for k, v in sources.items()}, 'history': history,
             'models': [], 'benchmark_cases': [], 'training_cases': []}
    frozen_training = read(BASE / 'sft_curve_data_v2/manifest.json')
    if frozen_training.get('final_frozen') and frozen_training.get('all_tests_protected'):
        state['production']['final_qualified'] = frozen_training.get('fresh_qualified_rows', 0)
        state['frozen_training_rows'] = frozen_training.get('training_rows')
        state['training_final_frozen'] = True
    next_receipt = read(BASE / 'runs/sft_next_snapshot_readback_cycle17.json')
    next_training = read(BASE / 'sft_curve_data_next_v2/manifest.json')
    if next_receipt.get('status') != 'passed' or not next_training:
        next_training = read(BASE / 'sft_curve_data_next_v1/manifest.json')
        next_receipt = read(BASE / 'runs/sft_next_snapshot_readback_cycle16.json')
    newest_receipt = read(BASE / 'runs/sft_next_snapshot_readback_cycle18.json')
    newest_data = read(BASE / 'sft_curve_data_next_v3/manifest.json')
    if newest_receipt.get('status') == 'passed' and newest_receipt.get('train_sha256') == newest_data.get('train_sha256'):
        next_training, next_receipt = newest_data, newest_receipt
    pointer = read(BASE / 'runs/current_next_training_snapshot.json')
    if pointer:
        manifest_path = (BASE / pointer['manifest_path']).resolve()
        readback_path = (BASE / pointer['readback_path']).resolve()
        if manifest_path.is_relative_to(BASE.resolve()) and readback_path.is_relative_to(BASE.resolve()):
            current_data, current_receipt = read(manifest_path), read(readback_path)
            if current_receipt.get('status') == 'passed' and current_data.get('train_sha256') == pointer.get('train_sha256') == current_receipt.get('train_sha256'):
                next_training, next_receipt = current_data, current_receipt
    if (next_training.get('final_frozen') and next_training.get('all_tests_protected')
            and next_receipt.get('status') == 'passed'
            and next_receipt.get('train_sha256') == next_training.get('train_sha256')):
        state['production']['final_qualified'] = next_training['fresh_qualified_rows']
        state['next_frozen_training_rows'] = next_training['training_rows']
    learned_root = BASE / 'runs/magicbrush_learned_scores_v1'
    learned = read(learned_root / 'summary.json') or read(learned_root / 'identity.json')
    learned_public = {key: learned[key] for key in ['protocol','benchmark','scheduled','clip_t'] if key in learned}
    learned_public['models'] = {}
    if learned.get('protocol') == 'magicbrush_original_clip_i_dino_v1':
        for model in MODELS:
            results = [read(p) for p in (learned_root / model).glob('*.json')]
            valid = [r for r in results if r.get('status') == 'computed']
            learned_public['models'][model] = {'scheduled':1053,'computed':len(valid),
                'output_unavailable':sum(r.get('status')=='output_unavailable' for r in results),
                'metric_pending':sum(r.get('status')=='metric_pending' for r in results),
                'metric_unrecorded':1053-len(results),
                'mean_clip_i':sum(r['metrics']['clip_i'] for r in valid)/len(valid) if valid else None,
                'mean_dino':sum(r['metrics']['dino'] for r in valid)/len(valid) if valid else None}
    state['magicbrush_learned_metrics'] = learned_public
    clip_text_root = BASE / 'runs/magicbrush_clip_t_scores_v1'
    clip_text = read(clip_text_root / 'summary.json') or read(clip_text_root / 'identity.json')
    clip_text_public = {key:clip_text[key] for key in ['protocol','benchmark','scheduled','empty_caption_count'] if key in clip_text}
    clip_text_public['models'] = {}
    if clip_text.get('protocol') == 'magicbrush_original_local_caption_clip_t_v1':
        for model in MODELS:
            results = [read(p) for p in (clip_text_root / model).glob('*.json')]
            valid = [r for r in results if r.get('status') == 'computed']
            clip_text_public['models'][model] = {'scheduled':1053,'computed':len(valid),
                'output_unavailable':sum(r.get('status')=='output_unavailable' for r in results),
                'image_features_pending':sum(r.get('status')=='image_features_pending' for r in results),
                'mean_clip_t':sum(r['clip_t'] for r in valid)/len(valid) if valid else None,
                'mean_oracle':sum(r['oracle_clip_t'] for r in valid)/len(valid) if valid else None,
                'empty_caption_cases_computed':sum(r['empty_original_caption'] for r in valid)}
    state['magicbrush_clip_t_metrics'] = clip_text_public
    emu_root = BASE / 'runs/emu_paper_metrics_v1'
    emu = read(emu_root / 'summary.json') or read(emu_root / 'identity.json')
    emu_public = {key: emu[key] for key in ['protocol', 'benchmark', 'scheduled', 'comparison_scope'] if key in emu}
    emu_public['models'] = {}
    if emu.get('protocol') == 'emu_paper_definitions_clip_b32_dino_s16_v1':
        for model in MODELS:
            results = [read(p) for p in (emu_root / model).glob('*.json')]
            valid = [r for r in results if r.get('status') == 'computed']
            emu_public['models'][model] = {'scheduled': 3589, 'computed': len(valid),
                'output_unavailable': sum(r.get('status') == 'output_unavailable' for r in results),
                'metric_pending': sum(r.get('status') == 'metric_pending' for r in results),
                'metric_unrecorded': 3589 - len(results),
                'means': {key: sum(r['metrics'][key] for r in valid) / len(valid) if valid else None
                          for key in ['clip_im', 'dino', 'clip_out', 'clip_dir', 'l1']}}
    state['emu_paper_metrics'] = emu_public
    emu_statistics = read(BASE / 'runs/emu_paper_metric_statistics_v1.json')
    if (emu_statistics.get('protocol') == emu.get('protocol') and
            emu_statistics.get('tasks_sha256') == emu.get('tasks_sha256')):
        for model, entry in emu_public['models'].items():
            stats = emu_statistics.get('models', {}).get(model, {})
            if (stats.get('complete_for_official_metrics') and entry['computed'] == 3589 and
                    all(abs(entry['means'][key] - stats['means'][key]) < 1e-9
                        for key in ['clip_im', 'dino', 'clip_out', 'clip_dir', 'l1'])):
                entry['ci95'] = stats['ci95']
                entry['source_families'] = stats['source_families']
        emu_public['bootstrap'] = emu_statistics.get('bootstrap')
    grouping = read(BASE / 'training_assets/emu_metric_text_v1/source_groups_manifest.json')
    if grouping.get('status') == 'passed':
        state['emu_source_groups'] = {key: grouping[key] for key in
            ['cases', 'official_image_families', 'exact_source_byte_groups', 'policy']}
    metric_assets = read(BASE / 'training_assets/metric_models/verified_manifest.json')
    state['official_metric_assets'] = {key: metric_assets[key] for key in ['status','updated','total_bytes'] if key in metric_assets}
    state['experiments'] = collect_experiments()
    state['experiment_html'] = render_experiments(state['experiments'])
    native_pixels = read(BASE / 'runs/native_pixel_metrics_v1/summary.json')
    state['native_pixel_metrics'] = {key: native_pixels[key] for key in
        ['updated', 'protocol', 'benchmark', 'scheduled', 'models', 'learned_metrics', 'comparison_scope']
        if key in native_pixels}
    pie_learned = read(BASE / 'runs/pie_learned_metrics_v1/summary.json')
    pie_statistics = read(BASE / 'runs/pie_metric_statistics_v1.json')
    if (pie_statistics.get('status') == 'passed' and
            pie_statistics.get('protocol') == pie_learned.get('protocol') and
            pie_statistics.get('tasks_sha256') == pie_learned.get('tasks_sha256')):
        for model, entry in pie_learned.get('results', {}).items():
            stats = pie_statistics.get('models', {}).get(model, {})
            if (stats.get('complete_for_official_metrics') and entry.get('computed') == 700 and
                    all(abs(value - stats['means'][key]) < 1e-9
                        for key, value in entry['means'].items() if value is not None)):
                entry['ci95'] = {key: stats['ci95'][key] for key in entry['means']}
        pie_learned['source_groups'] = pie_statistics['source_groups']
        pie_learned['bootstrap'] = pie_statistics['bootstrap']
    state['pie_learned_metrics'] = {key: pie_learned[key] for key in
        ['updated', 'protocol', 'benchmark', 'scheduled', 'results', 'comparison_scope', 'caption_policy', 'source_groups', 'bootstrap']
        if key in pie_learned}
    imgedit_native = read(BASE / 'runs/imgedit_native_metrics_v1/summary.json')
    state['imgedit_native_metrics'] = {key: imgedit_native[key] for key in
        ['updated', 'protocol', 'benchmark', 'scheduled', 'models', 'comparison_scope', 'overall_scope']
        if key in imgedit_native}
    imgedit_api = read(BASE / 'runs/imgedit_glm54_metrics_v1/summary.json')
    imgedit_statistics = read(BASE / 'runs/imgedit_glm54_statistics_v2.json') or read(BASE / 'runs/imgedit_glm54_statistics_v1.json')
    if (imgedit_statistics.get('status') == 'passed'
            and imgedit_statistics.get('protocol') == imgedit_api.get('protocol')
            and imgedit_statistics.get('tasks_sha256') == imgedit_api.get('tasks_sha256')):
        imgedit_api = imgedit_statistics
    state['imgedit_api_metrics'] = {key: imgedit_api[key] for key in
        ['updated', 'protocol', 'judge_model', 'benchmark', 'scheduled', 'models', 'comparison_scope', 'aggregate',
         'source_groups', 'bootstrap', 'denominator_policy']
        if key in imgedit_api}
    api_canary = read(BASE / 'runs/imgedit_glm54_canary_v1/summary.json')
    state['imgedit_api_canary'] = {'status': api_canary.get('status', 'pending'),
        'cases': len(api_canary.get('cases', [])),
        'complete_three_criteria': sum(row.get('format_passed') is True for row in api_canary.get('cases', [])),
        'negative_controls_passed': sum(row.get('negative_control_passed') is True
            for row in api_canary.get('cases', []) if row.get('fixture') in ['no_op', 'gray'])}
    gedit_download = read(BASE / 'training_assets/gedit_qwen72_awq/model/progress.json')
    gedit_files = gedit_download.get('files', {})
    gedit_rows = list(gedit_files.values()) if isinstance(gedit_files, dict) else gedit_files
    state['gedit_official_evaluator'] = {
        'status': gedit_download.get('status', 'not_started'),
        'model_loaded': gedit_download.get('model_loaded', False),
        'repo': gedit_download.get('repo'), 'revision': gedit_download.get('revision'),
        'updated': gedit_download.get('updated', gedit_download.get('finished')),
        'received_bytes': sum(row.get('bytes', 0) for row in gedit_rows),
        'total_bytes': gedit_download.get('total_bytes'),
        'official_scoring_complete': False}
    gedit_ready = read(BASE / 'runs/gedit_awq_metrics_v1/model_ready.json')
    gedit_canary = read(BASE / 'runs/gedit_awq_canary_v2/passed.json')
    state['gedit_official_evaluator']['model_loaded'] = gedit_ready.get('model_loaded', False)
    state['gedit_official_evaluator']['canary_passed'] = gedit_canary.get('status') == 'passed'
    gedit_scores = read(BASE / 'runs/gedit_awq_metrics_v1/summary.json')
    state['gedit_awq_metrics'] = {key: gedit_scores[key] for key in
        ['updated', 'protocol', 'tasks_sha256', 'scheduled', 'source_groups', 'models', 'comparison_scope']
        if key in gedit_scores}
    imgedit_schema = read(BASE / 'runs/imgedit_native_schema_audit_v1.json')
    if imgedit_schema.get('status') == 'passed':
        state['imgedit_native_schema'] = {key: imgedit_schema[key] for key in
            ['checked', 'scheduled', 'scope', 'models']}
    magic_pixels = read(BASE / 'runs/magicbrush_pixel_metrics_v1/summary.json')
    state['magicbrush_pixel_metrics'] = {key: magic_pixels[key] for key in
        ['updated', 'protocol', 'benchmark', 'scheduled', 'models', 'setting', 'learned_metrics']
        if key in magic_pixels}
    streaming = BASE / 'runs/official_teacher_benchmarks/summary_streaming.json'
    state['official_suite_results'] = read(streaming if streaming.exists() else BASE / 'runs/official_teacher_benchmarks/summary.json')
    glm_recovery = read(BASE / 'runs/official_teacher_benchmarks/glm_recovery_summary.json')
    for suite, values in glm_recovery.get('suites', {}).items():
        entry = state['official_suite_results'].get('suites', {}).get(suite)
        if entry is not None:
            entry['models']['GLM-5.4'] = values
    qwen_scores = read(BASE / 'runs/official_qwen_scores/summary.json')
    for suite, values in qwen_scores.get('suites', {}).items():
        entry = state['official_suite_results'].get('suites', {}).get(suite)
        if entry is not None:
            entry['models'].update(values['models'])
    # The old summaries use a different judge and may lag long batches. The
    # current table reads v3 per-case evidence for all five suites exclusively.
    formal = collect_formal_progress(BASE)
    if formal.get('suites'):
        state['official_suite_results'] = formal
    state['official_preparation'] = {suite: read(BASE / 'inputs' / (suite + '_test') / 'manifest.json')
                                     for suite in ['magicbrush', 'emu_edit', 'gedit', 'pie_bench']}
    live_launches = read(BASE / 'inputs/imgedit_recovery_20261130/gpu_launches.json', [])
    state['benchmark_execution'] = {
        'gpu_job': '512bdb4d628fd0aa', 'gpu_hardware_observed': 'A800 80GB × 8',
        'gpu_shards': [{'name': j['name'], 'model': j['model'], 'gpu': j['gpu'],
                        'cases': j['cases'], 'status': read(j['state']).get('status', 'not_started')}
                       for j in live_launches],
        'teacher_recovery': read(BASE / 'runs/teacher_benchmark_recovery_20261130.json').get('status', 'unknown'),
        'test_download_recovery': read(BASE / 'runs/official_range_downloads_20261130.json').get('status')
                                 or read(BASE / 'runs/official_tests_recovery_20261130.json').get('status', 'unknown'),
    }
    queue = read(BASE / 'runs/gpu_queue_progress.json')
    if queue.get('phases'):
        current = []
        for model, paths in queue['phases'].items():
            original = [j for j in live_launches if j['model'] == model]
            for i, path in enumerate(paths):
                current.append({'name': Path(path).stem, 'model': model,
                                'gpu': original[i]['gpu'] if i < len(original) else None,
                                'status': read(path).get('status', 'unknown')})
        state['benchmark_execution']['gpu_shards'] = current
        state['benchmark_execution']['queue'] = queue['models']
    inventory = read(BASE / 'legacy_inventory_audit_20261130.json')
    if inventory:
        legacy = inventory['legacy']
        state['inventory'] = {
            'checked': inventory['checked_utc'],
            'legacy_rows': legacy['rows'], 'legacy_rft': legacy['modes'].get('rft', 0),
            'legacy_ti': legacy['modes'].get('ti', 0),
            'legacy_sources': legacy['sources'], 'snapshot': legacy['snapshot'],
            'physical_volume': legacy['physical_volume'],
            'hash_verified': legacy['manifest_hash_match'],
            'combined_retained_rows': legacy['rows'] + len(rows),
            'early_sets': [{'label': x['label'], 'rows': x['rows']}
                           for x in inventory['early_comparison_sets']],
            'final_paper_audit': 'pending',
        }
        screened = read(BASE / 'retained_inventory_v1/summary.json')
        if screened:
            additional = max(0, len(rows) - screened['input_rows']['paper_new'])
            state['inventory']['unified'] = {
                'retained_rows': screened['unique_retained_rows'] + additional,
                'duplicate_export_rows': screened['duplicate_export_rows'],
                'initial_screen_checked': screened['unique_retained_rows'],
                'initial_screen_flagged': screened['initial_screen_status'].get('flagged_by_initial_screen', 0),
                'pending_final_audit': screened['initial_screen_status'].get('pending_final_paper_audit', 0),
                'new_pending_initial_screen': additional,
                'missing_source_image_paths': screened['missing_image_paths'],
                'final_qualified_rows': screened['final_qualified_rows'],
                'updated': screened['checked_utc'],
                'original_exports_modified': screened['original_exports_modified'],
                'dedup_policy': screened['dedup_policy'],
            }
    api_summary = read(BASE / 'runs/teacher_imgedit_v4/summary.json')
    image_summary = read(BASE / 'runs/image_scores/summary.json')
    for model in MODELS:
        item = api_summary.get('models', {}).get(model) or image_summary.get('models', {}).get(model, {})
        folders = {'Qwen-Image-2.1': 'qwenimage21_imgedit_v1', 'Qwen3.5-9B': 'native_qwen9_instruct_imgedit_v1', 'Qwen3.8-27B': 'native_qwen27_imgedit_v1'}
        recorded = len(list((BASE / 'runs' / folders[model] / 'cases').glob('*/result.json'))) if model in folders else item.get('attempted', 0)
        state['models'].append({'name': model, 'attempted': recorded,
                                'judged': item.get('judged', 0), 'pass': item.get('image_pass', 0),
                                'mean': item.get('mean_score_on_judged'), 'scheduled': 737})
    if formal.get('suites'):
        current = formal['suites']['imgedit']['models']
        state['models'] = [{'name': model, 'attempted': current[model]['recorded'],
                            'judged': current[model]['judged'], 'pass': current[model]['image_pass'],
                            'mean': current[model]['mean_score_on_judged'], 'scheduled': 737}
                           for model in MODELS]
    state['evaluation_updated'] = max((BASE / 'runs/teacher_imgedit_v4/summary.json').stat().st_mtime,
                                      (BASE / 'runs/image_scores/summary.json').stat().st_mtime)
    if formal.get('suites'):
        state['evaluation_updated'] = formal['updated']
    registry = read(BASE / 'five_suite_registry.json')
    state['suites'] = [{'name': s['name'], 'scope': s.get('split', s.get('setting', '官方 evaluation')),
                        'cases': s.get('metadata_turns', s.get('metadata_cases', s.get('verified_cases', s.get('expected_cases_from_paper')))),
                        'started': s['name'] == 'ImgEdit-Bench'} for s in registry['suites']]
    suite_keys = {'MagicBrush': 'magicbrush', 'Emu Edit': 'emu_edit', 'GEdit-Bench': 'gedit', 'PIE-Bench++': 'pie_bench'}
    for entry in state['suites']:
        key = suite_keys.get(entry['name'])
        if key:
            prepared = state['official_preparation'].get(key, {})
            scored = state['official_suite_results'].get('suites', {}).get(key, {})
            entry['prepared_cases'] = prepared.get('prepared_cases', 0)
            entry['started'] = any(r.get('attempted', 0) for r in scored.get('models', {}).values())
            if prepared.get('scheduled_full_cases') is not None:
                entry['cases'] = prepared['scheduled_full_cases']
    state['gpu'] = {'checked': previous.get('checked_utc'),
                    'stopped': sum(isinstance(v, dict) and v.get('status') == 'stopped' for v in previous.get('GPU_jobs', {}).values()),
                    'fresh_query': False}
    current_gpu = read(BASE / 'runs/current_gpu_evidence.json')
    if current_gpu:
        state['gpu'] = current_gpu
    rl = read(ROOT / 'outputs/rl_smoke_en_seed126_20261125/train/summary.json')
    ev = read(ROOT / 'outputs/rl_smoke_en_seed126_20261125/eval/summary.json')
    state['rl'] = {'date': '2026-11-25', 'updates': rl.get('optimizer_updates'),
                    'nonzero_update': rl.get('nonzero_update_verified'),
                    'tasks': ev.get('tasks'), 'passes': ev.get('judge_pass')}
    tasks = [json.loads(line) for line in (BASE / 'inputs/imgedit_singleturn/tasks.jsonl').read_text().splitlines() if line.strip()]
    folders = {'Qwen-Image-2.1': BASE / 'runs/qwenimage21_imgedit_v1/cases',
               'Qwen3.8-27B': BASE / 'runs/native_qwen27_imgedit_v1/cases',
               'Qwen3.5-9B': BASE / 'runs/native_qwen9_instruct_imgedit_v1/cases'}
    chosen = collections.Counter()
    # Deterministic task order and edit-category coverage, independent of scores.
    for task in tasks:
        category = task['edit_type']
        if chosen[category] >= 1:
            continue
        baseline = folders['Qwen-Image-2.1'] / task['id'] / 'result.json'
        if not baseline.is_file():
            continue
        case = {'id': task['id'], 'instruction': task['instruction'], 'type': category,
                'source': thumbnail(task['image']), 'outputs': {}}
        for model in MODELS:
            path = folders[model] / task['id'] / 'result.json' if model in folders else BASE / 'runs/teacher_imgedit_v4' / model / task['id'] / 'result.json'
            result = read(path)
            if not result:
                case['outputs'][model] = {'status': '尚无结果'}
                continue
            image = output_path(result)
            grade = (read(BASE / 'runs/paper_formal_scores_v3/imgedit' / model / f'{task["id"]}.json')
                     if formal.get('suites') else result if model not in folders
                     else read(BASE / 'runs/image_scores' / model / f'{task["id"]}.json'))
            case['outputs'][model] = {'status': result.get('status', 'unknown'),
                                       'image': thumbnail(image) if image else None,
                                       'mean': grade.get('mean_score'), 'scores': grade.get('scores', {})}
        if case['source']:
            state['benchmark_cases'].append(case)
            chosen[category] += 1
    picked = collections.Counter()
    # Recent examples, capped evenly across teacher/mode; no selection by score.
    for row in reversed(rows):
        meta = row['meta']
        key = (meta['teacher'], meta['mode'])
        if picked[key] >= 3:
            continue
        hashed = hashlib.sha256(meta['task_id'].encode()).hexdigest()
        record = read(production / 'records' / f'{hashed}_{meta["mode"]}.json')
        output = production / 'verified_outputs' / f'{hashed}_{meta["mode"]}.png'
        before, after = thumbnail(row['image']), thumbnail(output)
        if not before or not after:
            continue
        answer = json.loads(row['answer'])
        state['training_cases'].append({'id': row['id'], 'teacher': meta['teacher'], 'mode': meta['mode'],
                                       'source_name': meta['dataset'], 'source': before, 'output': after,
                                       'instruction': record.get('instruction', row['instruction'].split('Edit instruction:')[-1].strip()),
                                       'code': answer.get('executable_code', ''),
                                       'scores': record.get('judge', {}), 'time': record.get('ended_at')})
        picked[key] += 1
    encoded = json.dumps(state, ensure_ascii=False).replace('<', '\\u003c')
    page = TEMPLATE.read_text().replace('__STATE__', encoded).replace('__EXPERIMENTS__', state['experiment_html']).replace('__TOTAL__', f'{len(rows):,}').replace('__RFT__', f'{counts["rft"]:,}').replace('__TI__', f'{counts["ti"]:,}')
    write(OUT / 'index.html', page)
    write(OUT / 'progress.json', json.dumps(state, ensure_ascii=False, indent=2))
    write(OUT / 'README.md', '---\ntitle: Qwen Pixel-Edit · Live Research\nemoji: 🟩\ncolorFrom: green\ncolorTo: blue\nsdk: static\npinned: false\n---\n\nImage editing research: benchmark progress, teacher data construction and visual comparisons.\n')
    references = set()
    for case in state['benchmark_cases']:
        references.add(case['source'])
        references.update(v['image'] for v in case['outputs'].values() if v.get('image'))
    for case in state['training_cases']:
        references.update([case['source'], case['output']])
    missing = [name for name in references if not (OUT / name).is_file()]
    if missing:
        raise ValueError(f'Missing public images: {missing}')
    for name in references:
        with Image.open(OUT / name) as image:
            image.verify()
    # Never ship credentials or private absolute paths in the public payload.
    if '/mnt/bn/' in encoded or 'hf_' in encoded or 'ghp_' in encoded:
        raise ValueError('Private path or credential marker in public payload')
    print(json.dumps({'rows': len(rows), 'rft': counts['rft'], 'ti': counts['ti'],
                       'active': active, 'benchmark_examples': len(state['benchmark_cases']),
                       'training_examples': len(state['training_cases']), 'assets': len(references)}, ensure_ascii=False), flush=True)
    return OUT, references


def build():
    # Keep the existing publisher interface and use the concise progress page.
    from build_training_dashboard import build as build_current_training_page
    return build_current_training_page()


if __name__ == '__main__':
    build()
