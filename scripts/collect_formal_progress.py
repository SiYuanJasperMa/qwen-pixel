"""Read current per-case evidence without generating or grading any answer."""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time


MODELS = ['Qwen-Image-2.1', 'GPT-6.2-Sol', 'GPT-6.1-Sol',
          'DeepSeek-V4.1-Flash', 'GLM-5.4', 'Qwen3.8-27B', 'Qwen3.5-9B']
PROTOCOL = 'paper_gpt56sol_two_image_low_v3'


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def generation_root(base, suite, model):
    if model.startswith('Qwen'):
        names = {'Qwen-Image-2.1': 'qwenimage21_imgedit_v1',
                 'Qwen3.8-27B': 'native_qwen27_imgedit_v1',
                 'Qwen3.5-9B': 'native_qwen9_instruct_imgedit_v1'}
        return (base / 'runs' / names[model] / 'cases' if suite == 'imgedit'
                else base / 'runs/official_qwen_benchmarks' / suite / model / 'cases')
    return (base / 'runs/teacher_imgedit_v4' / model if suite == 'imgedit'
            else base / 'runs/official_teacher_benchmarks' / suite / model)


def verdict(task, generation, score, folder):
    if not generation:
        return 'generation_pending'
    if (generation.get('source_sha256') != task['source_sha256'] or
            generation.get('instruction') != task['instruction']):
        return 'identity_pending'
    if generation.get('status') == 'reserved_parallel_generation' and generation.get('parallel_manifest_sha256'):
        return 'generation_pending'
    if score and (score.get('source_sha256') != task['source_sha256'] or
                  score.get('instruction') != task['instruction'] or
                  score.get('judge_protocol') != PROTOCOL):
        return 'identity_pending'
    if score.get('status') == 'judged':
        return 'judged'
    output = generation.get('image') or (generation.get('execution') or {}).get('output')
    if output:
        return 'score_pending'
    usage = generation.get('call_metadata') or generation.get('usage') or {}
    completed = ('completion_tokens' in generation or 'output_tokens' in usage or
                 usage.get('finish_reason') in ('stop', 'length') or
                 any((folder / name).is_file() for name in ['visible_answer.txt', 'answer.json']))
    if not completed:
        return 'service_pending'
    from generation_protocol_failures import confirmed_protocol_failure
    if confirmed_protocol_failure(generation):
        return 'method_failure'
    error = str(generation.get('error') or (generation.get('execution') or {}).get('error') or '')
    infrastructure = ['TimeoutExpired', 'MemoryError', 'FileNotFoundError',
                      'No space left', 'quota exceeded', 'Resource temporarily unavailable',
                      'Execution slot', 'Connection broken']
    if any(text in error for text in infrastructure):
        return 'execution_pending'
    font_failure = all(text in error for text in ['ImageFont.truetype', 'arial.ttf', 'cannot open resource'])
    code_failure = any(text in error for text in ['ValueError', 'TypeError', 'NameError',
                       'AttributeError', 'SyntaxError', 'cv2.error', 'IndexError',
                       'AxisError', 'OverflowError'])
    if (font_failure or code_failure or generation.get('error_type') in
            ('ValueError', 'SyntaxError', 'JSONDecodeError') or usage.get('truncated')):
        return 'method_failure'
    return 'execution_pending'


def collect(base):
    import generation_protocol_failures
    root = base / 'runs/paper_formal_scores_v3'
    identity = read(root / 'identity.json')
    summary = {'updated': time.time(), 'judge_model': identity.get('judge_model'),
               'judge_protocol': identity.get('judge_protocol'), 'suites': {},
               'official_metrics_status': 'pending',
               'protocol_failure_helper_sha256': hashlib.sha256(Path(generation_protocol_failures.__file__).read_bytes()).hexdigest(),
               'denominator_policy': 'full frozen cases; unresolved service/execution evidence stays pending'}
    if identity.get('judge_protocol') != PROTOCOL:
        return summary
    for suite in ['magicbrush', 'emu_edit', 'gedit', 'pie_bench', 'imgedit']:
        directory = base / ('inputs/imgedit_singleturn' if suite == 'imgedit'
                            else 'inputs/' + suite + '_test')
        path = directory / 'tasks.jsonl'
        tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        manifest = read(directory / 'manifest.json')
        entry = {'scheduled_full_cases': len(tasks), 'prepared_cases': len(tasks),
                 'source_groups': manifest.get('source_groups'),
                 'tasks_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'models': {}}
        if suite == 'emu_edit':
            group_root = base / 'training_assets/emu_metric_text_v1'
            grouping = read(group_root / 'source_groups_manifest.json')
            group_path = group_root / 'source_groups.jsonl'
            if (grouping.get('status') == 'passed' and grouping.get('tasks_sha256') == entry['tasks_sha256']
                    and group_path.exists() and hashlib.sha256(group_path.read_bytes()).hexdigest() == grouping['source_groups_sha256']):
                entry['source_groups'] = grouping['official_image_families']
                entry['source_groups_policy'] = grouping['policy']
        summary['suites'][suite] = entry
        def collect_model(model):
            folder = generation_root(base, suite, model)
            generations = {p.parent.name: p for p in folder.glob('*/result.json')}
            scores = {p.stem: read(p) for p in (root / suite / model).glob('*.json')}
            counts = collections.Counter(); grades = []; passes = 0; recorded = 0
            for task in tasks:
                path = generations.get(task['id'])
                recorded += path is not None
                score = scores.get(task['id'], {})
                if path is None:
                    status = 'generation_pending'
                elif not score:
                    # A durable result file exists. Its business outcome is still
                    # unverified; do not read every large answer each page refresh.
                    status = 'result_pending'
                elif (score.get('source_sha256') != task['source_sha256'] or
                      score.get('instruction') != task['instruction'] or
                      score.get('case_id') != task['id'] or
                      score.get('judge_protocol') != PROTOCOL):
                    status = 'identity_pending'
                elif score.get('status') == 'judged':
                    # The immutable score records the already checked input.
                    status = 'judged'
                else:
                    status = verdict(task, read(path), score, folder / task['id'])
                counts[status] += 1
                if status == 'judged':
                    grades.append(score['mean_score']); passes += score.get('image_pass') is True
            completed = counts['judged'] + counts['method_failure']
            return model, {'attempted': recorded, 'recorded': recorded,
                **{key: counts[key] for key in ['judged', 'method_failure', 'generation_pending',
                   'service_pending', 'execution_pending', 'score_pending', 'identity_pending', 'result_pending']},
                'method_failures': counts['method_failure'], 'completed': completed,
                'image_pass': passes, 'mean_score_on_judged': sum(grades) / len(grades) if grades else None,
                'overall_pass_rate': passes / len(tasks) if completed == len(tasks) else None,
                'final_comparison_ready': completed == len(tasks)}
        with ThreadPoolExecutor(max_workers=8) as pool:
            entry['models'] = dict(pool.map(collect_model, MODELS))
    return summary

