"""Recover only locked, pre-completion rate rejections; persist replies before parsing."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image
from api_probe import native_call
from pixel.paper_judge_v3 import PROMPT

PROTOCOL = 'paper_gpt56sol_two_image_low_v3'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.' + str(os.getpid()) + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def parse(raw):
    decoder = json.JSONDecoder()
    scores = None
    for i, char in enumerate(raw):
        if char == '{':
            try:
                value, _ = decoder.raw_decode(raw[i:])
                if isinstance(value, dict) and 'instruction_adherence' in value:
                    scores = value
                    break
            except ValueError:
                pass
    keys = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
    if scores is None or any(type(scores.get(k)) not in (int, float) or not 1 <= scores[k] <= 5 for k in keys):
        raise ValueError('Invalid judge grades; completed reply is preserved, not reissued')
    if type(scores.get('target_extent_complete')) is not bool:
        raise ValueError('Missing extent verdict; completed reply is preserved, not reissued')
    return scores, sum(scores[k] for k in keys) / 4, scores['target_extent_complete'] and all(scores[k] >= 4 for k in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--delay-seconds', type=float, default=15)
    parser.add_argument('--min-age-seconds', type=float, default=600)
    parser.add_argument('--transport-limit', type=int, default=3)
    parser.add_argument('--backoff-seconds', type=float, default=60)
    args = parser.parse_args()
    if args.limit < 1 or not args.out.resolve().is_relative_to(args.project.resolve()):
        raise ValueError('Bounded recovery output must be inside the project')
    base = args.project / 'benchmarks/five_suite_20261128'
    tasks_file = base / 'inputs/editval200_v1/tasks.jsonl'
    manifest = read(tasks_file.with_name('manifest.json'))
    if sha(tasks_file) != manifest['tasks_sha256']:
        raise ValueError('Frozen validation input differs')
    tasks = {row['id']: row for row in map(json.loads, tasks_file.read_text().splitlines())}
    canary = read(base / 'runs/paper_judge_two_image_canary_v3/no_op.json')
    if not (base / 'runs/paper_judge_two_image_canary_v3/passed.json').exists() or canary['judge_protocol'] != PROTOCOL:
        raise ValueError('Matching fixed judge canary is required')
    score_root = base / 'runs/paper_checkpoint_scores_v3/editval'
    candidates = []
    for path in sorted(score_root.glob('SFT-*/*.json')):
        old = read(path)
        error = str(old.get('error', ''))
        if (old.get('status') == 'score_pending' and old.get('attempts', 0) >= 3
                and 'Raw-chat error' in error and '4055' in error
                and 'Too many requests' in error and '"extra": null' in error
                and time.time() - old.get('updated', 0) >= args.min_age_seconds):
            candidates.append(path)
    results = []
    for path in candidates[:args.limit]:
        model, case_id = path.parent.name, path.stem
        task = tasks[case_id]
        generation = read(base / 'runs/editval200_v1' / model / 'cases' / case_id / 'result.json')
        source = Path(task['image'])
        output = Path(generation.get('image') or (generation.get('execution') or {}).get('output') or '')
        if not output.is_file() or generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
            raise ValueError('Recovered output is missing or differs from its frozen input')
        if sha(source) != task['source_sha256']:
            raise ValueError('Source image changed')
        key = hashlib.sha256(json.dumps({'model': model, 'case': case_id, 'source': sha(source),
            'output': sha(output), 'instruction': task['instruction'], 'protocol': PROTOCOL,
            'prompt': hashlib.sha256(PROMPT.encode()).hexdigest()}, sort_keys=True).encode()).hexdigest()
        directory = args.out / key
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'recovery.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = read(path)
            if current.get('status') == 'judged':
                results.append({'case_id': case_id, 'status': 'already_judged', 'new_calls': 0})
                continue
            if current.get('status') != 'score_pending' or current.get('attempts', 0) < 3 or '4055' not in str(current.get('error', '')):
                results.append({'case_id': case_id, 'status': 'ownership_changed', 'new_calls': 0})
                continue
            reply = read(directory / 'completed_reply.json')
            attempt = read(directory / 'transport_attempt.json')
            if attempt and not reply:
                eligible_retry = (attempt['status'] == 'confirmed_rate_rejection'
                    and attempt.get('attempts', 1) < args.transport_limit
                    and time.time() - attempt.get('updated', 0) >= args.backoff_seconds)
                if not eligible_retry:
                    results.append({'case_id': case_id, 'status': attempt['status'], 'new_calls': 0})
                    continue
            write(directory / 'original_rate_rejection.json', current)
            with Image.open(source) as image:
                original = image.convert('RGB')
            with Image.open(output) as image:
                size, mode = list(image.size), image.mode
                edited = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB') if image.mode == 'RGBA' else image.convert('RGB')
            if edited.size != original.size:
                edited = edited.resize(original.size, Image.Resampling.LANCZOS)
            if not reply:
                attempts = attempt.get('attempts', 0) + 1
                write(directory / 'transport_attempt.json', {'status': 'request_started', 'case_id': case_id, 'key': key, 'started': time.time(), 'attempts': attempts})
                temp_root = base / 'runtime/paper_judge_tmp'
                temp_root.mkdir(parents=True, exist_ok=True)
                try:
                    with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
                        src, dst = Path(temporary) / 'source.png', Path(temporary) / 'result.png'
                        original.save(src)
                        edited.save(dst)
                        raw, info = native_call('GPT-5.6-Sol', src, task['instruction'], max_output_tokens=2048,
                            image_first=True, reasoning_effort='low',
                            system_message='You are an impartial image-edit quality evaluator. Return JSON scores only.',
                            prompt_template=PROMPT, extra_images=[('Image 2 is the edited result.', dst)])
                    reply = {'raw': raw, 'metadata': info, 'key': key, 'source_sha256': sha(source), 'output_sha256': sha(output)}
                    write(directory / 'completed_reply.json', reply)
                    write(directory / 'transport_attempt.json', {'status': 'completed_reply_saved', 'case_id': case_id, 'key': key, 'attempts': attempts})
                except Exception as error:
                    failure = {'status': 'confirmed_rate_rejection' if '4055' in str(error) else 'transport_unverified',
                               'case_id': case_id, 'key': key, 'error_type': type(error).__name__, 'error': str(error)[:800],
                               'attempts': attempts, 'updated': time.time()}
                    write(directory / 'transport_attempt.json', failure)
                    results.append({**failure, 'new_calls': 1})
                    print(json.dumps(results[-1]), flush=True)
                    time.sleep(args.delay_seconds)
                    continue
            if reply['key'] != key or reply['source_sha256'] != sha(source) or reply['output_sha256'] != sha(output):
                raise ValueError('Saved completed reply identity differs')
            try:
                scores, mean, passed = parse(reply['raw'])
            except ValueError as error:
                row = {'case_id': case_id, 'status': 'completed_reply_unparsed', 'error': str(error)}
                write(directory / 'parse_result.json', row)
                results.append(row)
                continue
            if type(scores.get('pass')) is bool and scores['pass'] != passed:
                row = {'case_id': case_id, 'status': 'owner_review_required', 'raw_pass': scores['pass'], 'criterion_pass': passed}
                write(directory / 'parse_result.json', row)
                results.append(row)
                continue
            row = {'case_id': case_id, 'model': model, 'benchmark': task.get('benchmark'),
                'instruction': task['instruction'], 'source_sha256': sha(source), 'output_sha256': sha(output),
                'judge': scores, 'judge_model': 'GPT-5.6-Sol', 'judge_protocol': PROTOCOL,
                'mean_score': mean, 'image_pass': passed, 'call_metadata': reply['metadata'],
                'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(), 'status': 'judged',
                'updated': time.time(), 'output': str(output), 'completed_reply_path': str(directory / 'completed_reply.json'),
                'alignment': {'source_size': list(original.size), 'native_output_size': size, 'native_output_mode': mode,
                              'output_resized': size != list(original.size), 'evaluation_canvas': 'source RGB dimensions',
                              'resampling': 'Lanczos when needed'}, 'recovery': 'locked rate rejection; original evidence preserved'}
            write(path, row)
            results.append({'case_id': case_id, 'status': 'judged', 'image_pass': passed, 'completed_reply_preserved': True})
            print(json.dumps(results[-1]), flush=True)
            time.sleep(args.delay_seconds)
    summary = {'editing_model_calls': 0, 'candidate_locked_rate_rejections': len(candidates),
               'processed': len(results), 'results': results, 'completed_replies_are_never_reissued': True}
    write(args.out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
