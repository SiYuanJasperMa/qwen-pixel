"""Run a matched three-call refinement evaluation from immutable single-call outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

CODE = Path(__file__).resolve().parents[1]
for path in (CODE, CODE / 'scripts', CODE / 'benchmarks/five_suite_20261128', CODE / 'rl'):
    sys.path.insert(0, str(path))
from benchmark_radar.agentic_core import (MODEL, NAME, PROTOCOL, SYSTEM, budget_tokens,
                                        candidate_identity, feedback_prompt, paired_metrics,
                                        parse_action, update_artifact, source_only_helpers)
from benchmark_radar.run import read, sha, write, judge
from qwen4_pixel.judge_pacing import JudgeRequestPacer


class Pending(RuntimeError):
    pass


def baseline_code(case, record):
    directories = [case]
    provenance = record.get('cache_provenance') or {}
    if provenance.get('source_record'):
        directories.append(Path(provenance['source_record']).parent)
    for directory in directories:
        program = directory / 'program.py'
        if program.is_file():
            return program.read_text()
        for filename in ('answer.json', 'visible_answer.txt'):
            path = directory / filename
            if path.is_file():
                try:
                    from api_probe import parse_answer
                    return parse_answer(path.read_text())['executable_code']
                except ValueError:
                    continue
    return ''


def initial_artifact(task, baseline_root, case, baseline_model=MODEL):
    source_case = baseline_root / 'generation' / baseline_model / 'cases' / task['id']
    record = read(source_case / 'result.json')
    score_path = baseline_root / 'scores' / baseline_model / (task['id'] + '.json')
    score = read(score_path)
    candidate_identity(task, record, score, expected_model=baseline_model)
    if sha(task['image']) != task['source_sha256']:
        raise ValueError('Fixed source image changed')
    code = baseline_code(source_case, record)
    execution = record.get('execution') or (record.get('cache_provenance') or {}).get('record', {}).get('execution') or {}
    image = record.get('image')
    current = None
    if image:
        if not Path(image).is_file() or (score.get('output_sha256') and sha(image) != score['output_sha256']):
            raise ValueError('Baseline edited image changed')
        image_copy = case / 'turn_0/edited.png'
        image_copy.parent.mkdir(parents=True, exist_ok=True)
        if not image_copy.exists():
            image_copy.symlink_to(Path(image).resolve())
        current = {'image': str(image_copy), 'code': code,
                   'execution': {**execution, 'status': 'passed', 'output': str(image_copy)}}
        execution = current['execution']
    elif not execution:
        execution = {'status': 'parse_error', 'output': None,
                     'error': record.get('error') or 'Initial single-call produced no executable edited image'}
    provenance = {'baseline_record': str(source_case / 'result.json'),
                  'baseline_record_sha256': sha(source_case / 'result.json'),
                  'baseline_score': str(score_path), 'baseline_score_sha256': sha(score_path),
                  'initial_reply_reused': True, 'initial_image_sha256': sha(image) if image else None}
    provenance['initial_call_metadata'] = (record.get('call_metadata') or
        (record.get('cache_provenance') or {}).get('record', {}).get('usage'))
    # Keep scoring evidence separate. It is never used by the actor or for stopping.
    write(case / 'baseline_provenance.json', provenance)
    return code, execution, current, provenance


def feedback_image(task, current, turn):
    """Show the same RGB source canvas used by the frozen judge, without scores."""
    if current is None:
        return None
    from PIL import Image
    with Image.open(task['image']) as source:
        size = source.size
    with Image.open(current['image']) as edited:
        if edited.mode == 'RGB' and edited.size == size:
            return Path(current['image'])
        result = (Image.alpha_composite(Image.new('RGBA', edited.size, 'white'), edited).convert('RGB')
                  if edited.mode == 'RGBA' else edited.convert('RGB'))
        if result.size != size:
            result = result.resize(size, Image.Resampling.LANCZOS)
        destination = turn / 'feedback_rgb.png'
        result.save(destination)
        return destination


def run_episode(task, plan, call, encoding):
    from api_probe import audit
    from build_teacher_magicbrush_inpaint import run_code
    root = Path(plan['root'])
    model = plan.get('baseline_model', MODEL)
    name = plan.get('model_name', NAME)
    protocol = plan.get('protocol_id', PROTOCOL)
    case = root / 'generation' / name / 'cases' / task['id']
    case.mkdir(parents=True, exist_ok=True)
    result_path = case / 'result.json'
    old = read(result_path)
    if old:
        if any(old.get(k) != task[k] for k in ('id', 'instruction', 'source_sha256')):
            raise ValueError('Do not replace a different episode')
        if old.get('status') != 'service_pending':
            return old
        raise Pending('A previous unresolved actor call remains; no blind replay')
    latest_code, execution, current, provenance = initial_artifact(task, Path(plan['baseline_root']), case, model)
    turns, end_reason = [], 'max_calls'
    for round_index in (1, 2):
        turn = case / ('turn_' + str(round_index))
        turn.mkdir(exist_ok=True)
        action = read(turn / 'action.json')
        if action is None:
            prompt = feedback_prompt(task, latest_code, execution, current is not None, round_index)
            budget = budget_tokens(prompt, encoding)
            omitted = not budget['within_budget']
            if omitted:
                prompt = feedback_prompt(task, '[Previous program omitted to fit the fixed context budget. '
                    'Use the source, current artifact and execution feedback to write a complete replacement.]',
                    execution, current is not None, round_index)
                budget = budget_tokens(prompt, encoding)
            write(turn / 'input.json', {'source': task['image'], 'source_sha256': task['source_sha256'],
                  'current_image': current['image'] if current else None, 'prompt_template': prompt,
                  'system': SYSTEM, 'budget': budget, 'judge_feedback_supplied': False,
                  'target_image_supplied': False, 'prior_program_omitted_for_context': omitted,
                  'prior_program_sha256': hashlib.sha256(latest_code.encode()).hexdigest()})
            if not budget['within_budget']:
                end_reason = 'context_budget'
                break
            text_path = turn / 'visible_answer.txt'
            metadata_path = turn / 'call_metadata.json'
            if not text_path.exists():
                started = turn / 'call_started.json'
                if started.exists():
                    raise Pending('Started actor call lacks a complete response; no replay')
                write(started, {'at': time.time(), 'model': model, 'logical_call': round_index + 1,
                                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
                observation = feedback_image(task, current, turn)
                for attempt in range(4):
                    write(turn / ('attempt_' + str(attempt) + '.json'), {'started_at': time.time()})
                    try:
                        text, metadata = call(model, Path(task['image']), task['instruction'],
                             max_output_tokens=8192, reasoning_effort='high', system_message=SYSTEM,
                             prompt_template=prompt, extra_images=[('Image 2: current valid edited artifact on source RGB canvas.',
                             observation)] if observation else None)
                        if metadata['native_model'] != plan.get('expected_native_model', 'gpt-6.1-sol__dev'):
                            raise ValueError('Unexpected actual native actor model')
                        text_path.write_text(text)
                        write(metadata_path, metadata)
                        if metadata['finish_reason'] == 'length':
                            action = {'decision': 'refine', 'parse_error': 'Model response exhausted output budget'}
                        break
                    except Exception as error:
                        message = str(error)[:1000]
                        write(turn / ('attempt_' + str(attempt) + '_error.json'),
                              {'at': time.time(), 'type': type(error).__name__, 'error': message})
                        rejected = ('Raw-chat HTTP status 429' in message or
                                    ('Raw-chat error' in message and '4055' in message))
                        if rejected and attempt < 3:
                            time.sleep(60 * (attempt + 1))
                            continue
                        if 'Incomplete model output: length' in message:
                            write(metadata_path, {'finish_reason': 'length', 'usage': None,
                                                  'raw_reply_unavailable_from_caller': True})
                            action = {'decision': 'refine', 'parse_error': 'Model response exhausted output budget'}
                            break
                        raise Pending(message) from error
            if action is None:
                try:
                    action = parse_action(text_path.read_text())
                except ValueError as error:
                    action = {'decision': 'refine', 'parse_error': str(error)}
            write(turn / 'action.json', action)
        if action['decision'] == 'finish':
            turns.append({'round': round_index, 'decision': 'finish', 'reason': action.get('reason'),
                          'call_metadata': read(turn / 'call_metadata.json')})
            end_reason = 'agent_finish'
            break
        proposed = action.get('executable_code')
        saved_execution = read(turn / 'execution.json')
        if saved_execution is not None:
            execution = saved_execution
        else:
            try:
                if action.get('parse_error'):
                    raise ValueError(action['parse_error'])
                audit(proposed)
                source_only_helpers(proposed)
                from full_grpo_protocol import validate_edit_program
                validate_edit_program({'executable_code': proposed})
                (turn / 'program.py').write_text(proposed)
                execution = run_code(proposed, Path(task['image']), turn / 'edited.png', timeout=60)
            except (ValueError, SyntaxError, TypeError) as error:
                execution = {'status': 'parse_error', 'error': str(error), 'output': None}
            write(turn / 'execution.json', execution)
        error_text = str(execution.get('error') or '')
        if any(marker in error_text for marker in ('No space left', 'Disk quota', 'Permission denied',
                                                  "No module named 'cv2'", "No module named 'numpy'")):
            raise Pending('Executor infrastructure failure: ' + error_text[-400:])
        current = update_artifact(current, proposed, execution)
        latest_code = proposed or latest_code
        turns.append({'round': round_index, 'decision': 'refine', 'reason': action.get('reason'),
                      'execution': execution, 'current_image': current['image'] if current else None,
                      'call_metadata': read(turn / 'call_metadata.json')})
    result = {k: task[k] for k in ('id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction')}
    result.update(model=name, actor_model=model, protocol=protocol,
                  status='generated' if current else 'method_failure', model_call_complete=True,
                  image=current['image'] if current else None, turns=turns, logical_model_calls=1 + len(turns),
                  end_reason=end_reason, initial_reply_reused=True, provenance=provenance,
                  selection='last valid transaction, agent finish or fixed budget; never judge-selected',
                  finished_at=time.time())
    write(result_path, result)
    return result


def score_episode(task, plan, grader):
    root = Path(plan['root'])
    name = plan.get('model_name', NAME)
    model = plan.get('baseline_model', MODEL)
    destination = root / 'scores' / name / (task['id'] + '.json')
    existing = read(destination)
    if existing and existing.get('status') in ('judged', 'method_failure'):
        return
    generation = read(root / 'generation' / name / 'cases' / task['id'] / 'result.json')
    if not generation or generation.get('status') == 'service_pending':
        return
    record = {k: task[k] for k in ('id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction')}
    record.update(model=name, at=time.time(), generation_protocol=plan.get('protocol_id', PROTOCOL))
    image = generation.get('image')
    if not image:
        write(destination, {**record, 'status': 'method_failure', 'image_pass': False})
        return
    baseline_score_path = Path(plan['baseline_root']) / 'scores' / model / (task['id'] + '.json')
    baseline_score = read(baseline_score_path)
    if baseline_score.get('output_sha256') == sha(image):
        write(destination, {**baseline_score, **record, 'status': 'judged', 'output': image,
                            'score_cache_source': str(baseline_score_path), 'score_cache_sha256': sha(baseline_score_path)})
        return
    for attempt in range(4):
        try:
            value = grader(task, image, plan, root, destination.with_suffix('.raw.json'))
            write(destination, {**record, **value, 'status': 'judged', 'output': image})
            return
        except Exception as error:
            write(destination, {**record, 'status': 'score_pending', 'error': str(error)[:800], 'attempt': attempt})
            rejected = ('Raw-chat HTTP status 429' in str(error) or
                        ('Raw-chat error' in str(error) and '4055' in str(error)))
            if rejected and attempt < 3:
                time.sleep(30 * (attempt + 1))
                continue
            return


def summarize(plan):
    root, baseline = Path(plan['root']), Path(plan['baseline_root'])
    name, model = plan.get('model_name', NAME), plan.get('baseline_model', MODEL)
    tasks = [json.loads(line) for line in (root / 'inputs/tasks.jsonl').read_text().splitlines()]
    suites, all_pairs, budget_counts = {}, [], {}
    for suite in plan['benchmarks']:
        selected = [task for task in tasks if task['benchmark'] == suite]
        pairs, generated, complete = [], 0, 0
        for task in selected:
            result = read(root / 'generation' / name / 'cases' / task['id'] / 'result.json')
            score = read(root / 'scores' / name / (task['id'] + '.json'))
            old = read(baseline / 'scores' / model / (task['id'] + '.json'))
            generated += bool(result and result.get('image'))
            if result and result.get('status') != 'service_pending':
                complete += 1
                calls = str(result['logical_model_calls'])
                budget_counts[calls] = budget_counts.get(calls, 0) + 1
            if score and score.get('status') in ('judged', 'method_failure'):
                pairs.append((old['image_pass'] is True, score['image_pass'] is True))
        all_pairs.extend(pairs)
        metrics = paired_metrics(pairs)
        metrics.update(scheduled=len(selected), episodes_complete=complete, produced_images=generated,
                       complete=len(pairs) == len(selected),
                       baseline_rate=sum(a for a, b in pairs) / len(selected) if len(pairs) == len(selected) else None,
                       agentic_rate=sum(b for a, b in pairs) / len(selected) if len(pairs) == len(selected) else None)
        suites[suite] = metrics
    data = {'observed_at': time.time(), 'protocol': plan.get('protocol_id', PROTOCOL), 'model': name,
            'planned_cases': len(tasks), 'completed_pairs': len(all_pairs), 'suites': suites,
            'paired': paired_metrics(all_pairs), 'model_call_counts': budget_counts,
            'all_complete': len(all_pairs) == len(tasks), 'initial_reply_reused': True,
            'no_target_or_judge_feedback': True, 'maximum_logical_calls': 3}
    write(root / 'summary.json', data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--canary', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    root = Path(plan['root'])
    if sha(root / 'inputs/tasks.jsonl') != plan['tasks_sha256']:
        raise ValueError('Frozen evaluation task manifest changed')
    tasks = [json.loads(line) for line in (root / 'inputs/tasks.jsonl').read_text().splitlines()]
    if len(tasks) != 500 or len({t['id'] for t in tasks}) != 500:
        raise ValueError('Exactly the original 500 fixed cases required')
    inventory_file = root / 'inputs/baseline_inventory.json'
    if sha(inventory_file) != plan['baseline_inventory_sha256']:
        raise ValueError('Frozen baseline inventory changed')
    for record in read(inventory_file):
        source_case = Path(plan['baseline_root']) / 'generation' / MODEL / 'cases' / record['id'] / 'result.json'
        source_score = Path(plan['baseline_root']) / 'scores' / MODEL / (record['id'] + '.json')
        if sha(source_case) != record['generation_sha256'] or sha(source_score) != record['score_sha256']:
            raise ValueError('Frozen baseline generation or score changed')
    if args.canary:
        ids = set(plan['canary_ids'])
        tasks = [task for task in tasks if task['id'] in ids]
    else:
        # Interleave suites so progress is balanced, independent of outcome.
        grouped = [[t for t in tasks if t['benchmark'] == suite] for suite in plan['benchmarks']]
        tasks = [group[index] for index in range(100) for group in grouped]
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = plan['api_auth_file']
    os.environ['TMPDIR'] = str(root / 'runtime/tmp')
    os.environ['TIKTOKEN_CACHE_DIR'] = str(root / 'runtime/tiktoken')
    for name in ('tmp', 'tiktoken'):
        (root / 'runtime' / name).mkdir(parents=True, exist_ok=True)
    import tiktoken
    encoding = tiktoken.get_encoding('o200k_base')
    from api_probe import native_call
    actor_call = JudgeRequestPacer(1.9, 60).wrap(native_call)
    import benchmark_radar.run as score_module
    score_module.JUDGE_NATIVE_CALL = JudgeRequestPacer(2, 30).wrap(native_call)
    write(root / ('canary_ready.json' if args.canary else 'model_ready.json'),
          {'at': time.time(), 'model': MODEL, 'code_release': str(CODE),
           'protocol': PROTOCOL, 'actor_workers': min(plan['actor_workers'], len(tasks))})
    lock = threading.Lock()
    def one(task):
        try:
            run_episode(task, plan, actor_call, encoding)
            score_episode(task, plan, judge)
        except Pending as error:
            case = root / 'generation' / NAME / 'cases' / task['id']
            write(case / 'result.json', {**task, 'model': NAME, 'status': 'service_pending',
                                       'error': str(error)[:1000], 'image': None,
                                       'model_call_complete': False, 'protocol': PROTOCOL})
        with lock:
            data = summarize(plan)
        print(json.dumps({'case': task['id'], 'completed_pairs': data['completed_pairs'],
                          'planned_cases': 500, 'all_complete': data['all_complete']}), flush=True)
    # Separate judge concurrency from actor concurrency without sending scores to the actor.
    semaphore = threading.Semaphore(plan['judge_workers'])
    original_judge = score_episode
    def score_limited(task, plan_, grader):
        with semaphore:
            return original_judge(task, plan_, grader)
    globals()['score_episode'] = score_limited
    with ThreadPoolExecutor(max_workers=min(plan['actor_workers'], len(tasks))) as pool:
        for future in as_completed([pool.submit(one, task) for task in tasks]):
            future.result()
    data = summarize(plan)
    write(root / ('canary_finished.json' if args.canary else 'finished.json'),
          {'at': time.time(), 'processed_cases': len(tasks), 'summary': data})


if __name__ == '__main__':
    main()
