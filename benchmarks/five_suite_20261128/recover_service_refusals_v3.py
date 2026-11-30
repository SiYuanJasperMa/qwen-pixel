"""Recover a frozen list of empty 4055 replies, without rescanning after each call."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

sys.dont_write_bytecode = True


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def refused(row, folder):
    completed = bool(row.get('usage') or row.get('call_metadata') or row.get('completed_reply_saved'))
    completed = completed or any((folder / name).exists() for name in
        ['answer.json', 'program.py', 'visible_answer.txt', 'service_completion_v2.json', 'service_completion_v3.json'])
    return bool(row) and not completed and '4055' in str(row.get('error', ''))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-rounds', type=int, default=3)
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    manifest = read(args.manifest)
    model = manifest['model']
    if model not in ['GPT-6.2-Sol', 'GLM-5.4'] or manifest['policy'] != 'empty_4055_without_completion':
        raise ValueError('Recovery scope is not authorized by the frozen manifest')
    sys.path.insert(0, str(base))
    sys.path.insert(0, str(args.project))
    os.environ['TMPDIR'] = str(base / 'runtime/tmp')
    os.environ['QWEN_PIXEL_EXEC_SLOT_DIR'] = str(base / 'runtime/execution_slots')
    if sha(base / 'api_probe.py') != manifest['api_probe_sha256']:
        raise ValueError('Original evaluation API helper changed')
    from api_probe import native_call, parse_answer, audit, run_code
    tasks = {}
    for suite, digest in manifest['tasks_sha256'].items():
        if suite not in ['magicbrush', 'emu_edit', 'gedit', 'pie_bench']:
            raise ValueError('Unexpected benchmark scope')
        path = base / 'inputs' / (suite + '_test') / 'tasks.jsonl'
        if sha(path) != digest:
            raise ValueError('Frozen official task list changed')
        for line in path.read_text().splitlines():
            task = json.loads(line)
            tasks[(suite, task['id'])] = task
    cases = manifest['cases'][:args.limit] if args.limit else manifest['cases']
    if len({(r['suite'], r['case_id']) for r in cases}) != len(cases):
        raise ValueError('Duplicate recovery targets')
    stop = threading.Event()
    for signum in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(signum, lambda *_: stop.set())
    counters = {'calls': 0, 'completed_replies': 0, 'images': 0, 'service_refusals': 0,
                'other_service_errors': 0, 'completed_failures': 0, 'already_completed_or_ineligible': 0}
    state = {'model': model, 'manifest_sha256': sha(args.manifest), 'script_sha256': sha(Path(__file__)),
             'scheduled': len(cases), 'concurrency': 1, 'caller_max_output_tokens': 8192,
             'input_order': 'original formal text then image', 'reasoning_effort': 'high',
             'policy': 'retry only empty 4055; one completed reply; no repair or selection',
             'started': time.time(), 'inflight': None, 'counters': counters}
    def save():
        write(args.state, state)
    save()
    for round_index in range(args.max_rounds):
        if stop.is_set():
            break
        state['round'] = round_index + 1
        attempted = 0
        for candidate in cases:
            if stop.is_set():
                break
            suite, case_id = candidate['suite'], candidate['case_id']
            task = tasks[(suite, case_id)]
            folder = base / 'runs/official_teacher_benchmarks' / suite / model / case_id
            path = folder / 'result.json'
            row = read(path)
            if not refused(row, folder):
                counters['already_completed_or_ineligible'] += 1
                continue
            if row['source_sha256'] != task['source_sha256'] or row['instruction'] != task['instruction']:
                raise ValueError('Original case input identity changed')
            if sha(Path(task['image'])) != task['source_sha256']:
                raise ValueError('Frozen source bytes changed')
            cooldown = min(300, 30 * max(1, row.get('transport_attempts', 0)))
            if time.time() - row.get('ended_at', 0) < cooldown:
                continue
            history = folder / 'service_recovery_history/original_result_v3.json'
            if not history.exists():
                write(history, row)
            row['transport_attempts'] = row.get('transport_attempts', 0) + 1
            row['recovery_protocol'] = 'frozen_empty_4055_single_worker_v3'
            state['inflight'] = {'suite': suite, 'case_id': case_id, 'started': time.time()}
            attempted += 1
            counters['calls'] += 1
            save()
            try:
                text, info = native_call(model, Path(task['image']), task['instruction'], max_output_tokens=8192,
                                         image_first=False, reasoning_effort='high')
                write(folder / 'service_completion_v3.json', {'text': text, 'usage': info, 'model': model,
                    'case_id': case_id, 'instruction': task['instruction'], 'source_sha256': task['source_sha256'], 'received': time.time()})
                row.update(usage=info, completed_reply_saved=True)
                row.pop('error', None)
                row.pop('error_type', None)
                write(path, row)
                counters['completed_replies'] += 1
                answer = parse_answer(text)
                write(folder / 'answer.json', answer)
                audit(answer['executable_code'])
                (folder / 'program.py').write_text(answer['executable_code'])
                execution = run_code(answer['executable_code'], Path(task['image']), folder / 'edited.png')
                row.update(execution=execution, executed=execution['status'] == 'passed',
                           status='generated_output_pending_judge' if execution['status'] == 'passed' else 'execution_failure')
                counters['images'] += row['executed']
                counters['completed_failures'] += not row['executed']
            except Exception as exc:
                error = str(exc)[:600]
                pending = '4055' in error and not (folder / 'service_completion_v3.json').exists()
                row.update(status='service_rate_limited_pending' if pending else 'evaluation_error', error_type=type(exc).__name__, error=error)
                counters['service_refusals'] += pending
                counters['completed_failures'] += not pending and row.get('completed_reply_saved', False)
                counters['other_service_errors'] += not pending and not row.get('completed_reply_saved', False)
                if pending:
                    row.setdefault('transport_rejections', []).append({'code': 4055, 'time': time.time(), 'error': error})
            row['ended_at'] = time.time()
            write(path, row)
            state.update(inflight=None, updated=time.time(), last={'suite': suite, 'case_id': case_id, 'status': row['status']})
            save()
            print(json.dumps({'model': model, 'case_id': case_id, 'suite': suite, 'status': row['status'], 'counters': counters}), flush=True)
            stop.wait(min(300, 30 * row['transport_attempts']) if row['status'] == 'service_rate_limited_pending' else 3)
        if not attempted:
            stop.wait(30)
    outcomes = {'complete_with_image': 0, 'complete_without_image': 0,
                'empty_4055_pending': 0, 'other_error_or_unknown': 0}
    for candidate in cases:
        folder = base / 'runs/official_teacher_benchmarks' / candidate['suite'] / model / candidate['case_id']
        row = read(folder / 'result.json')
        completed = bool(row.get('usage') or row.get('call_metadata') or row.get('completed_reply_saved'))
        completed = completed or any((folder / name).exists() for name in
            ['answer.json', 'service_completion_v2.json', 'service_completion_v3.json'])
        output = row.get('image') or (row.get('execution') or {}).get('output')
        if completed:
            key = 'complete_with_image' if output and Path(output).is_file() else 'complete_without_image'
        else:
            key = 'empty_4055_pending' if refused(row, folder) else 'other_error_or_unknown'
        outcomes[key] += 1
    if sum(outcomes.values()) != len(cases):
        raise ValueError('Recovery target denominator is incomplete')
    state.update(inflight=None, stopped=stop.is_set(), unique_target_outcomes=outcomes,
                 phase='stopped' if stop.is_set() else 'bounded_rounds_finished', finished=time.time())
    save()


if __name__ == '__main__':
    main()
