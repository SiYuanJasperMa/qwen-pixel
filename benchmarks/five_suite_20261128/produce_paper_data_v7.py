"""Training-only RFT/TI production with paced raw-chat calls and rate-limit recovery.

Confirmed 4055 replies back off and drain instead of consuming the task list. A later
run in the same output directory re-arms rate-limited judges and re-requests only
teacher targets that were never saved; complete replies are never regenerated.
"""
import os
from pathlib import Path
CODE_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ['QWEN_PIXEL_RUNTIME_ROOT'])
PROJECT = BASE.parents[1]
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TMPDIR'] = str(BASE / 'runtime/tmp')
os.environ['QWEN_PIXEL_EXEC_SLOT_DIR'] = str(BASE / 'runtime/execution_slots')
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import shutil
import signal
import threading
import time
from PIL import Image, ImageOps
import numpy as np
from pixel.data_language import english_task, english_supervision
from pixel.production_policy import edit_family
from pixel.cached_outcome_judge import cached_judge, write as durable_write
from build_teacher_magicbrush_inpaint import run_code
import fcntl
import api_probe
from api_probe import SYSTEM, PROMPT, native_call, parse_answer, audit

_GOVERN = {'call': native_call, 'rate_limited': False}


def install_api_governance(lock_path, min_interval, stop):
    """Pace raw-chat calls across processes; back off only on confirmed 4055."""
    original = api_probe.native_call
    delays = [30, 60, 120, 240, 480]
    def paced(*args, **kwargs):
        for attempt in range(len(delays) + 1):
            if stop.is_set():
                raise RuntimeError('Rate-limited production is draining; call not started')
            with open(lock_path, 'a') as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    wait = float(Path(lock_path).read_text() or 0) + min_interval - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    Path(lock_path).write_text(str(time.time()))
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
            try:
                return original(*args, **kwargs)
            except RuntimeError as exc:
                if '4055' not in str(exc):
                    raise
                if attempt >= len(delays):
                    _GOVERN['rate_limited'] = True
                    stop.set()
                    raise
                time.sleep(delays[attempt])
    _GOVERN['call'] = paced
    api_probe.native_call = paced


def judge_edit(directory, source, edited, instruction, strict_extent=False):
    if not strict_extent:
        raise ValueError('New production requires complete target verification')
    return cached_judge(directory, source, edited, instruction)

FIELDS = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
def strict(judge):
    return judge.get('target_extent_complete') is True and all(
        isinstance(judge.get(k), (int, float)) and not isinstance(judge[k], bool)
        and 4 <= judge[k] <= 5 for k in FIELDS)

def teacher_prompt(concise_target_tokens):
    if not concise_target_tokens:
        return PROMPT
    return PROMPT + (
        f"\nConstruct compact training supervision, aiming for at most {concise_target_tokens} "
        "output tokens for the entire JSON answer, including code. Keep all required fields "
        "and one complete executable program. Use small vectorized masks, reusable helpers, "
        "and source-relative geometry. Avoid lengthy coordinate tables, pixel enumeration, "
        "duplicated code, and unnecessary narrative. Preserve every requested change and "
        "the source grounding; never substitute an incomplete or placeholder program.\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', required=True)
    p.add_argument('--legacy-snapshot', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--teacher-models', nargs='+', default=['GPT-6.1-Sol'])
    p.add_argument('--allowed-datasets', nargs='+', default=['ultraedit', 'anyedit', 'maskedit_scene', 'maskedit_en', 'sciforma'])
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--work-dir')
    p.add_argument('--teacher-max-output-tokens', type=int, default=8192)
    p.add_argument('--concise-target-tokens', type=int, default=0)
    p.add_argument('--api-min-interval', type=float, default=0.)
    p.add_argument('--api-rate-lock')
    p.add_argument('--rearm-rate-limited-judges', action='store_true')
    args = p.parse_args()
    if not 0 <= args.api_min_interval <= 60:
        raise ValueError('API call interval must be between 0 and 60 seconds')
    if args.workers < 1 or args.workers > 128:
        raise ValueError('Worker count must be between 1 and 128')
    if any(t not in ['GPT-6.1-Sol', 'GPT-6.2-Sol'] for t in args.teacher_models):
        raise ValueError('Teacher must be an explicitly supported production model')
    if any(d not in ['ultraedit', 'anyedit', 'maskedit_scene', 'maskedit_en', 'sciforma'] for d in args.allowed_datasets):
        raise ValueError('Only approved training datasets may enter production')
    if not 512 <= args.teacher_max_output_tokens <= 16384:
        raise ValueError('Teacher output cap must be between 512 and 16384 tokens')
    if not 0 <= args.concise_target_tokens <= args.teacher_max_output_tokens:
        raise ValueError('Compact supervision target must fit the teacher output cap')
    generation_prompt = teacher_prompt(args.concise_target_tokens)
    generation_policy = {'max_output_tokens': args.teacher_max_output_tokens,
        'concise_target_tokens': args.concise_target_tokens,
        'teacher_prompt_sha256': hashlib.sha256(generation_prompt.encode()).hexdigest(),
        'teacher_models': args.teacher_models, 'producer_version': 6}
    out = Path(args.out).resolve()
    if not out.is_relative_to(BASE.resolve()):
        raise ValueError('Keep new data on the physical cloud experiment directory')
    for name in ['records', 'images', 'verified_outputs', 'work']:
        (out / name).mkdir(parents=True, exist_ok=True)
    work_root = Path(args.work_dir).resolve() if args.work_dir else out / 'work'
    if not work_root.is_relative_to(out):
        raise ValueError('Temporary work must remain under the cloud production directory')
    work_root.mkdir(parents=True, exist_ok=True)
    legacy_ids = {json.loads(x)['meta']['task_id'] for x in Path(args.legacy_snapshot).read_text().splitlines() if x.strip()}
    lock = threading.RLock()
    stop = threading.Event()
    for signum in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(signum, lambda *_: stop.set())
    if args.api_min_interval > 0:
        install_api_governance(args.api_rate_lock or str(out / 'api_rate.lock'), args.api_min_interval, stop)
    if args.rearm_rate_limited_judges:
        rearmed = 0
        for path in (out / 'judge_completed_replies').glob('*/attempt.json'):
            attempt = json.loads(path.read_text())
            if attempt.get('status') == 'confirmed_rate_rejection' and attempt.get('attempts', 0) > 0:
                attempt.update(previous_attempts=attempt['attempts'], attempts=0, rearmed_at=time.time())
                path.write_text(json.dumps(attempt, indent=2) + '\n')
                rearmed += 1
        print(json.dumps({'rearmed_rate_limited_judges': rearmed}), flush=True)
    totals = {'attempted_responses': 0, 'image_verified_rows': 0, 'final_qualified_rows': 0,
              'rft_verified': 0, 'ti_verified': 0, 'inflight_tasks': 0, 'workers': args.workers, 'teacher_models': args.teacher_models,
              'allowed_datasets': args.allowed_datasets, 'producer_version': 7}
    existing_candidates = out / 'sft_candidates.jsonl'
    completed_candidate_modes = set()
    prior_status = out / 'status.json'
    if prior_status.exists():
        totals['attempted_responses'] = json.loads(prior_status.read_text()).get('attempted_responses', 0)
    if existing_candidates.exists():
        for line in existing_candidates.read_text().splitlines():
            row = json.loads(line)
            key = (row['meta']['task_id'], row['meta']['mode'])
            if key in completed_candidate_modes:
                continue
            completed_candidate_modes.add(key)
            totals['image_verified_rows'] += 1
            totals[row['meta']['mode'] + '_verified'] += 1
    seen = set()
    client = out / 'judge_completed_replies'
    def publish(state='running'):
        with lock:
            temporary = out / 'status.tmp'
            temporary.write_text(json.dumps({'state': state, 'updated': time.time(), **totals,
                'rate_limited': _GOVERN['rate_limited'],
                'final_audit': 'pending five-benchmark decontamination, source-grounding, text checks and processor budget'}, indent=2) + '\n')
            os.replace(temporary, out / 'status.json')
    def source(image_path, destination):
        image = ImageOps.exif_transpose(Image.open(image_path)).convert('RGB')
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        image.save(destination)
        return image
    def construct(task):
        if stop.is_set():
            return
        task_key = hashlib.sha256(task['id'].encode()).hexdigest()
        teacher = args.teacher_models[int(task_key[:8], 16) % len(args.teacher_models)]
        work = work_root / task_key
        work.mkdir(exist_ok=True)
        with lock:
            totals['inflight_tasks'] += 1
            publish()
        try:
            # Check storage before spending a new teacher call. A quota failure
            # drains in-flight work and prevents further queued tasks from calling.
            probe = work / 'write_probe'
            with probe.open('wb') as stream:
                stream.write(os.urandom(1024 * 1024))
                stream.flush()
                os.fsync(stream.fileno())
            probe.unlink()
            src = work / 'source.png'
            source_image = source(task['image'], src)
            source_hash = hashlib.sha256(str(source_image.size).encode() + source_image.tobytes()).hexdigest()
            persistent_source = out / 'images' / (source_hash + '.png')
            with lock:
                if not persistent_source.exists():
                    shutil.copyfile(src, persistent_source)
            target = work / 'target.png'
            target_quality = None
            rft_semantic_failure = False
            for mode in ['rft', 'ti']:
                record_path = out / 'records' / (task_key + '_' + mode + '.json')
                cached_target = out / 'completed_sft_targets' / (task_key + '_' + mode + '.json')
                previous = json.loads(record_path.read_text()) if record_path.exists() else {}
                resumable_judge = (previous.get('status') == 'construction_error'
                    and previous.get('error_type') == 'RuntimeError'
                    and any(text in previous.get('error', '') for text in ['4055', 'Judge pending', 'Rate-limited']))
                if (record_path.exists() and not resumable_judge) or (task['id'], mode) in completed_candidate_modes:
                    continue
                if mode == 'ti':
                    reference = task.get('target_image')
                    if not reference or not Path(reference).exists():
                        continue
                    source(reference, target)
                    target_quality = judge_edit(client, str(src), str(target), task['instruction'], strict_extent=True)
                    if not strict(target_quality):
                        record_path.write_text(json.dumps({'task_id': task['id'], 'mode': 'ti',
                            'status': 'reference_not_qualified', 'reference_judge': target_quality}, indent=2) + '\n')
                        continue
                record = {'task_id': task['id'], 'dataset': task['dataset'], 'mode': mode,
                          'teacher': teacher, 'split': 'train', 'original_split': task['original_split'],
                          'source_group_id': task['source_group_id'], 'origin': task.get('origin'),
                          'instruction': task['instruction'], 'source_rgb_sha256': source_hash,
                          'source_size': list(source_image.size), 'parent_image': task['image'],
                          'source_version': task.get('normalization', 'recorded source normalized without upscaling'),
                          'final_qualified': False, 'started_at': time.time()}
                record['source_image'] = str(persistent_source)
                record['teacher_generation_policy'] = generation_policy
                try:
                    reply_path = out / 'completed_sft_targets' / (task_key + '_' + mode + '.json')
                    reply_identity = {'task_id': task['id'], 'mode': mode, 'teacher': teacher,
                        'source_rgb_sha256': source_hash, 'instruction': task['instruction'],
                        'target_sha256': hashlib.sha256(target.read_bytes()).hexdigest() if mode == 'ti' else None}
                    reply_identity['teacher_generation_policy'] = generation_policy
                    if reply_path.exists():
                        saved = json.loads(reply_path.read_text())
                        if saved['identity'] != reply_identity:
                            raise ValueError('Stored complete SFT target belongs to another input')
                        text, info = saved['text'], saved['metadata']
                    else:
                        text, info = _GOVERN['call'](teacher, src, task['instruction'], target if mode == 'ti' else None,
                            max_output_tokens=args.teacher_max_output_tokens, prompt_template=generation_prompt)
                        durable_write(reply_path, {'identity': reply_identity, 'text': text, 'metadata': info,
                            'role': 'complete SFT target; no HTTP request or transport archive'})
                    record['usage'] = info
                    record['completed_sft_target_path'] = str(reply_path)
                    answer = parse_answer(text)
                    code = answer['executable_code']
                    record['code_sha256'] = hashlib.sha256(code.encode()).hexdigest()
                    record['code'] = code
                    record['answer'] = answer
                    if not english_supervision({'reasoning': answer, 'code': code}):
                        raise ValueError('Non-English supervision')
                    audit(code)
                    first, replay = work / (mode + '.png'), work / (mode + '_replay.png')
                    execution = run_code(code, src, first)
                    record['execution'] = execution
                    if execution['status'] != 'passed':
                        raise ValueError('Program execution failed')
                    pending_output = out / 'awaiting_final_judge' / (task_key + '_' + mode + '.png')
                    pending_output.parent.mkdir(exist_ok=True)
                    shutil.copyfile(first, pending_output)
                    record['unjudged_output_image'] = str(pending_output)
                    second = run_code(code, src, replay)
                    if second['status'] != 'passed':
                        raise ValueError('Program replay failed')
                    with Image.open(first) as output, Image.open(replay) as repeat:
                        if output.mode != 'RGB' or output.size != repeat.size or output.tobytes() != repeat.tobytes():
                            raise ValueError('RGB/replay validation failed')
                        aligned = output.resize(source_image.size, Image.Resampling.LANCZOS)
                        changed = float(np.mean(np.any(np.asarray(aligned) != np.asarray(source_image), axis=-1)))
                    if changed <= 0:
                        raise ValueError('No visible edit')
                    judgment = judge_edit(client, str(src), str(first), task['instruction'], strict_extent=True)
                    record.update(judge=judgment, changed_pixel_fraction=changed,
                                  code_sha256=hashlib.sha256(code.encode()).hexdigest())
                    verified = strict(judgment)
                    record['status'] = 'image_verified_pending_final_audit' if verified else 'image_rejected'
                    if mode == 'rft':
                        rft_semantic_failure = not verified
                    if mode == 'ti':
                        record['construction_role'] = 'semantic_rescue' if rft_semantic_failure else 'independent_enrichment_attempt'
                        record['reference_validity_judge'] = target_quality
                    if verified:
                        persistent_output = out / 'verified_outputs' / (task_key + '_' + mode + '.png')
                        shutil.copyfile(first, persistent_output)
                        record.update(source_image=str(persistent_source), output_image=str(persistent_output),
                                      output_sha256=hashlib.sha256(first.read_bytes()).hexdigest())
                        row = {'id': task['id'] + '__' + mode + '_paper5', 'system': SYSTEM,
                               'instruction': PROMPT.format(instruction=task['instruction']),
                               'image': str(persistent_source), 'answer': json.dumps(answer, ensure_ascii=False),
                               'meta': {k: record[k] for k in ['task_id', 'dataset', 'mode', 'teacher', 'split', 'source_group_id', 'source_rgb_sha256', 'code_sha256']}}
                        row['meta'].update(quality_status='image_verified_pending_final_audit', final_qualified=False,
                                           target_visible_to_student=False, input_image_count=1)
                        with lock:
                            with (out / 'sft_candidates.jsonl').open('a') as stream:
                                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                            totals['image_verified_rows'] += 1
                            totals[mode + '_verified'] += 1
                            completed_candidate_modes.add((task['id'], mode))
                except Exception as exc:
                    if isinstance(exc, OSError) and exc.errno in [28, 122]:
                        stop.set()
                    record.update(status='construction_error', error_type=type(exc).__name__, error=str(exc)[:1000])
                record['ended_at'] = time.time()
                # Complete teacher targets and rendered images remain durable
                # when transport or grading fails; never regenerate them blindly.
                record.pop('answer', None)
                record.pop('code', None)
                record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
                with lock:
                    totals['attempted_responses'] += 1
                    publish()
                print(json.dumps({k: record.get(k) for k in ['task_id', 'teacher', 'mode', 'status']}), flush=True)
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno in [28, 122]:
                stop.set()
            print(json.dumps({'task_id': task['id'], 'task_error': type(exc).__name__}), flush=True)
        finally:
            shutil.rmtree(work)
            with lock:
                totals['inflight_tasks'] -= 1
                try:
                    publish('draining_after_storage_error' if stop.is_set() else 'running')
                except OSError as exc:
                    if exc.errno in [28, 122]:
                        stop.set()
                    else:
                        raise
    publish('loading_training_only_pool')
    while not stop.is_set():
        task_map = {}
        for line in Path(args.tasks).read_text().splitlines():
            if not line.strip():
                continue
            task = json.loads(line)
            if task['id'] in seen or task['id'] in legacy_ids:
                continue
            if task.get('dataset') not in args.allowed_datasets:
                continue
            if task.get('split') != 'train' or task.get('original_split') != 'train' or not english_task(task):
                continue
            if not task.get('source_group_id') or not task.get('origin'):
                continue
            if task.get('reference_images') or task.get('input_image_count', 1) != 1:
                continue
            prior = task_map.get(task['id'])
            if prior and any(prior.get(k) != task.get(k) for k in ['image', 'instruction', 'source_group_id']):
                raise RuntimeError('Training task ID has conflicting source versions')
            task_map[task['id']] = task
        tasks = list(task_map.values())
        tasks.sort(key=lambda t: (edit_family(t) not in ['photometric', 'graphic_layout', 'object_removal'],
                                  hashlib.sha256(t['id'].encode()).hexdigest()))
        if args.limit:
            tasks = tasks[:args.limit]
        with lock:
            totals['eligible_new_tasks_this_round'] = len(tasks)
            publish('running' if tasks else 'waiting_for_new_training_tasks')
        if tasks:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(construct, t) for t in tasks]
                for future in as_completed(futures):
                    future.result()
            seen.update(t['id'] for t in tasks)
        if args.limit:
            break
        stop.wait(30)
    publish('stopped_rate_limited' if _GOVERN['rate_limited'] else 'stopped' if stop.is_set() else 'pilot_complete')

if __name__ == '__main__':
    main()
