"""Run the frozen scorer on a worker with portable auth and completed-reply caching."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--auth-file', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--exit-when-complete', action='store_true')
    args = parser.parse_args()
    if args.auth_file.stat().st_mode & 0o077:
        raise ValueError('Native grading credentials must be owner-only')
    base = args.project / 'benchmarks/five_suite_20261128'
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = str(args.auth_file)
    os.environ['QWEN_PIXEL_PROJECT'] = str(args.project)
    os.environ['TMPDIR'] = str(base / 'runs/scorer_runtime_v5/tmp')
    runtime = base / 'runs/scorer_runtime_v5'
    (runtime / 'tmp').mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    lock_path = args.out / 'scorer.lock' if args.models else base / 'runs/checkpoint_scorer_worker_v6.lock'
    lock = lock_path.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import score_current_checkpoints as scorer
    import pixel.paper_judge_v3 as grader
    import api_probe
    scorer.BASE = base
    grader.BASE = runtime
    old_call = api_probe.native_call
    cache = base / 'runs/completed_judge_replies_v5'
    legacy_cache = base / 'runtime/completed_judge_replies_v4'

    def cached_call(model, source, instruction, reference=None, **kwargs):
        identity = {'model': model, 'source_png_sha256': sha(source),
                    'instruction': instruction,
                    'reference_sha256': sha(reference) if reference else None,
                    'extra_images': [(label, sha(path)) for label, path in kwargs.get('extra_images', [])],
                    'options': {k: v for k, v in kwargs.items() if k != 'extra_images'}}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (key + '.json')
        with (cache / (key + '.lock')).open('a+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            existing = path if path.exists() else legacy_cache / (key + '.json')
            if existing.exists():
                saved = json.loads(existing.read_text())
                if saved['request_identity'] != json.loads(json.dumps(identity)):
                    raise ValueError('Completed judge cache identity mismatch')
                return saved['raw_reply'], {**saved['metadata'], 'completed_reply_reused': True}
            failure_path = cache / (key + '.failure.json')
            if failure_path.exists() or (legacy_cache / (key + '.failure.json')).exists():
                raise RuntimeError('Previous grading transport outcome needs review; no request repeated')
            try:
                from pixel.execution_capacity import execution_slot
                with execution_slot(base / 'runs/judge_api_gate_v1', 1) as queued_seconds:
                    raw, metadata = old_call(model, source, instruction, reference, **kwargs)
                metadata = {**metadata, 'judge_api_queue_seconds': queued_seconds}
            except Exception as exc:
                if '4055' not in str(exc):
                    write(failure_path, {'request_identity': identity,
                        'error_type': type(exc).__name__, 'error': str(exc)[:500],
                        'requires_review': True, 'failed_at': time.time()})
                raise
            # Persist a completed response before the frozen grader parses it.
            write(path, {'request_identity': identity, 'raw_reply': raw,
                         'metadata': metadata, 'saved_at': time.time()})
            return raw, {**metadata, 'completed_reply_reused': False}

    api_probe.native_call = cached_call
    output = args.out.resolve()
    if not output.is_relative_to((base/'runs').resolve()):raise ValueError('Scoring output must remain in campaign runs')
    recovery = output / 'worker_v6_recovery'
    recovered = []
    blocked = []
    for path in output.glob('editval/*/*.json'):
        row = json.loads(path.read_text())
        if row.get('status') != 'score_pending':
            continue
        if '4055' in str(row.get('error', '')):
            archive = recovery / path.relative_to(output)
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                archive.write_bytes(path.read_bytes())
            recovered.append({'path': str(path), 'original_sha256': sha(path),
                              'previous_attempts': row.get('attempts'), 'reason': 'explicit rate-limit rejection'})
            # An explicit rejected request has no completed grading reply.
            path.unlink()
        else:
            blocked.append(str(path))
            # Preserve ambiguous old errors without requesting a second completed reply.
            archive = recovery / path.relative_to(output)
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                archive.write_bytes(path.read_bytes())
            write(path, {**row, 'attempts': max(3, row.get('attempts', 0))})
    write(recovery / 'receipt.json', {'status': 'ready', 'rate_limit_recovery': recovered,
        'ambiguous_pending_held': blocked, 'workers': args.workers,
        'wrapper_sha256': sha(__file__), 'frozen_scorer_sha256': sha(scorer.__file__),
        'frozen_grader_sha256': sha(grader.__file__), 'completed_replies_cached': True})
    sys.argv = [scorer.__file__, '--judge-model', 'GPT-5.6-Sol',
                '--canary-dir', str(base / 'runs/paper_judge_two_image_canary_v3'),
                '--scope', 'checkpoints', '--workers', str(args.workers), '--out', str(output)]
    if args.models:
        sys.argv += ['--models', *args.models]
    if args.exit_when_complete:
        sys.argv += ['--exit-when-complete']
    scorer.main()


if __name__ == '__main__':
    main()
