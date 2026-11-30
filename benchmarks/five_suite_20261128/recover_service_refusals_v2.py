"""One-worker recovery of explicit empty 4055 replies, preserving completions."""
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


def write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def refused(row, folder):
    completed = bool(row.get('usage') or row.get('call_metadata') or
                     (folder / 'answer.json').exists() or (folder / 'service_completion_v2.json').exists())
    return not completed and ('4055' in str(row.get('error', '')) or
                              row.get('status') == 'service_rate_limited_pending')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', choices=['GLM-5.4'], default='GLM-5.4')
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    sys.path.insert(0, str(base))
    sys.path.insert(0, str(args.project))
    os.environ['TMPDIR'] = str(base / 'runtime/tmp')
    os.environ['QWEN_PIXEL_EXEC_SLOT_DIR'] = str(base / 'runtime/execution_slots')
    from api_probe import native_call, parse_answer, audit, run_code
    root = base / 'runs/official_teacher_benchmarks'
    stop = threading.Event()
    for signum in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(signum, lambda *_: stop.set())
    while not stop.is_set():
        todo = []
        for suite in ['magicbrush', 'emu_edit', 'gedit', 'pie_bench']:
            path = base / 'inputs' / (suite + '_test') / 'tasks.jsonl'
            for line in path.read_text().splitlines():
                task = json.loads(line)
                folder = root / suite / args.model / task['id']
                row = read(folder / 'result.json')
                if row and refused(row, folder):
                    todo.append((row.get('transport_attempts', 0), task['id'], suite, task, folder))
        if not todo:
            stop.wait(60)
            continue
        _, _, suite, task, folder = min(todo, key=lambda x: (x[0], x[1]))
        path = folder / 'result.json'
        row = read(path)
        if not refused(row, folder):
            continue
        if row.get('source_sha256') != task['source_sha256'] or row.get('instruction') != task['instruction']:
            raise ValueError('Refused case input identity changed')
        if hashlib.sha256(Path(task['image']).read_bytes()).hexdigest() != task['source_sha256']:
            raise ValueError('Frozen source bytes changed')
        history = folder / 'service_recovery_history/original_result_v2.json'
        if not history.exists():
            write(history, row)
        row['transport_attempts'] = row.get('transport_attempts', 0) + 1
        row['recovery_protocol'] = 'one_worker_empty_4055_only_v2'
        try:
            text, usage = native_call(args.model, Path(task['image']), task['instruction'])
            # Persist the complete reply before parse, execution, or scoring.
            write(folder / 'service_completion_v2.json', {'text': text, 'usage': usage,
                    'model': args.model, 'case_id': task['id'], 'source_sha256': task['source_sha256'],
                    'instruction': task['instruction'], 'received_at': time.time()})
            row['usage'] = usage
            row['completed_reply_saved'] = True
            row.pop('error', None)
            row.pop('error_type', None)
            write(path, row)
            answer = parse_answer(text)
            write(folder / 'answer.json', answer)
            code = answer['executable_code']
            audit(code)
            (folder / 'program.py').write_text(code)
            execution = run_code(code, Path(task['image']), folder / 'edited.png')
            row.update(execution=execution, executed=execution['status'] == 'passed',
                       status='generated_output_pending_judge' if execution['status'] == 'passed' else 'execution_failure')
        except Exception as exc:
            message = str(exc)[:600]
            pending = '4055' in message and not (folder / 'service_completion_v2.json').exists()
            row.update(error_type=type(exc).__name__, error=message,
                       status='service_rate_limited_pending' if pending else 'evaluation_error')
            if pending:
                row.setdefault('transport_rejections', []).append({'code': 4055, 'time': time.time(), 'message': message})
        row['ended_at'] = time.time()
        write(path, row)
        print(json.dumps({'suite': suite, 'case_id': task['id'], 'status': row['status'],
                          'transport_attempts': row['transport_attempts'],
                          'completed_reply_saved': row.get('completed_reply_saved', False)}), flush=True)
        stop.wait(min(300, 30 * row['transport_attempts']) if row['status'] == 'service_rate_limited_pending' else 3)


if __name__ == '__main__':
    main()
