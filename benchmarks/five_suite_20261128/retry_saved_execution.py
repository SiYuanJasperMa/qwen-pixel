"""Replay one saved timeout once, preserving the original completed answer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != args.code_commit:
        raise ValueError('Execution checkout differs from declared commit')
    base = args.project / 'benchmarks/five_suite_20261128'
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure
    configure()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / 'scripts'))
    import build_teacher_magicbrush_inpaint as executor
    # Freeze the executor before API helper imports add workspace search paths.
    from api_probe import audit, parse_answer
    fixed_helper = repo / 'scripts/build_teacher_magicbrush_inpaint.py'
    if Path(executor.__file__).resolve() != fixed_helper.resolve():
        raise ValueError('Executor did not load from the declared checkout')
    if sha(fixed_helper) != sha(args.project / 'scripts/build_teacher_magicbrush_inpaint.py'):
        raise ValueError('Current baseline executor differs; cannot call this an identical replay')
    tasks_path = base / 'inputs/editval200_v1/tasks.jsonl'
    manifest = json.loads((tasks_path.parent / 'manifest.json').read_text())
    if sha(tasks_path) != manifest['tasks_sha256']:
        raise ValueError('Frozen validation changed')
    matches = [t for t in map(json.loads, tasks_path.read_text().splitlines()) if t['id'] == args.case_id]
    if len(matches) != 1:
        raise ValueError('Expected one frozen validation case')
    task = matches[0]
    folder = base / 'runs/editval200_v1' / args.model / 'cases' / args.case_id
    result_path = folder / 'result.json'
    receipt_path = folder / 'execution_retry_v1.json'
    if receipt_path.exists():
        raise ValueError('Execution replay receipt already exists; inspect instead of repeating')
    original = json.loads(result_path.read_text())
    if original.get('image') or (original.get('execution') or {}).get('status') != 'timeout':
        raise ValueError('Only an existing execution timeout without an image may be replayed')
    meta = original.get('call_metadata') or {}
    if not meta.get('output_tokens') or meta.get('truncated'):
        raise ValueError('No complete saved model response')
    if original['instruction'] != task['instruction'] or original['source_sha256'] != task['source_sha256']:
        raise ValueError('Original completion differs from frozen task')
    source = Path(task['image'])
    if sha(source) != task['source_sha256']:
        raise ValueError('Frozen source changed')
    code_path, answer_path = folder / 'program.py', folder / 'visible_answer.txt'
    code = code_path.read_text()
    if code != parse_answer(answer_path.read_text())['executable_code']:
        raise ValueError('Saved program differs from the completed model answer')
    audit(code)
    hashes = {str(p.name): sha(p) for p in [result_path, code_path, answer_path]}
    history = folder / 'execution_retry_history'
    history.mkdir(exist_ok=True)
    (history / 'original_result_v1.json').write_bytes(result_path.read_bytes())
    receipt = {'status': 'started', 'case_id': args.case_id, 'model': args.model,
               'code_commit': actual, 'source_sha256': task['source_sha256'],
               'original_hashes': hashes, 'executor_sha256': sha(fixed_helper),
               'timeout_seconds': 60, 'model_calls': 0, 'started': time.time(),
               'policy': 'same completed answer, program, source, and 60-second deadline; one execution replay'}
    write(receipt_path, receipt)
    print(json.dumps(receipt), flush=True)
    output = folder / 'edited_execution_retry_v1.png'
    execution = executor.run_code(code, source, output, timeout=60)
    if sha(code_path) != hashes[code_path.name] or sha(answer_path) != hashes[answer_path.name]:
        raise ValueError('Saved completion changed during execution')
    if sha(result_path) != hashes[result_path.name]:
        raise ValueError('Original result changed during execution; do not overwrite')
    receipt.update(status='output_recovered' if execution['status'] == 'passed' else 'replay_did_not_produce_output',
                   execution=execution, finished=time.time())
    if execution['status'] == 'passed':
        receipt['output_sha256'] = sha(output)
        original.update(image=str(output), execution=execution, status='generated_pending_score',
                        execution_retry_receipt='execution_retry_v1.json')
        write(result_path, original)
        # A former scorer may have prematurely called any completed timeout a
        # method failure. Keep that record and score the recovered same-code image.
        score_path = base / 'runs/paper_scores_v3/editval' / args.model / (args.case_id + '.json')
        if score_path.exists():
            score = json.loads(score_path.read_text())
            if score.get('status') in ('method_failure', 'output_unavailable'):
                target = score_path.parent / 'execution_retry_history'
                target.mkdir(exist_ok=True)
                destination = target / score_path.name
                if destination.exists():
                    raise ValueError('Scoring history already exists')
                score_path.rename(destination)
    write(receipt_path, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
