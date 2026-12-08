"""Generate or score one output per frozen case, preserving all started calls."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time

CODE = Path(__file__).resolve().parents[1]
BASE = CODE / 'benchmarks/five_suite_20261128'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(CODE / 'scripts'))
JUDGE_NATIVE_CALL = None


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def cache_record(project, model, task):
    old = project / 'benchmarks/five_suite_20261128/runs'
    suite = {'MagicBrush': 'magicbrush', 'Emu Edit': 'emu_edit', 'PIE-Bench++': 'pie_bench',
             'GEdit-Bench': 'gedit', 'ImgEdit-Bench': 'imgedit'}.get(task['benchmark'])
    if not suite:
        return None
    if model == 'Qwen-Image-2.1':
        path = (old / 'qwenimage21_imgedit_v1/cases' / task['id'] / 'result.json'
                if suite == 'imgedit' else old / 'official_qwen_benchmarks' / suite / model / 'cases' / task['id'] / 'result.json')
    else:
        path = (old / 'teacher_imgedit_v4' / model / task['id'] / 'result.json'
                if suite == 'imgedit' else old / 'official_teacher_benchmarks' / suite / model / task['id'] / 'result.json')
    record = read(path)
    if not record or record.get('source_sha256') != task['source_sha256'] or record.get('instruction') != task['instruction']:
        return None
    if model == 'Qwen-Image-2.1':
        identity = record.get('identity', {})
        if (identity.get('model_revision') != 'd26bb61231c349cf6b7896fa83353113880e1ba3'
                or identity.get('steps') != 40 or identity.get('seed_per_case') != 42
                or identity.get('outputs_per_case') != 1):
            return None
    else:
        # Old ImgEdit used a different actor rubric: preserve it, evaluate anew.
        if suite == 'imgedit':
            return None
        metadata = record.get('usage', {})
        if metadata.get('caller_max_output_tokens') != 8192 or metadata.get('reasoning_effort') != 'high':
            return None
        if metadata.get('native_model') != 'gpt-6.1-sol__dev':
            return None
    image = record.get('image') or (record.get('execution') or {}).get('output')
    if image and not Path(image).is_file() and record.get('native_image') and Path(record['native_image']).is_file():
        image = record['native_image']
    completed = bool(image or (record.get('usage') or {}).get('finish_reason') or record.get('finish_reason'))
    if not completed or (image and not Path(image).is_file()):
        return None
    if model == 'Qwen-Image-2.1' and not image:
        return None
    return {'source_record': str(path), 'source_record_sha256': sha(path), 'record': record,
            'image': image, 'model_call_complete': True}


def snapshot(root, model, tasks):
    groups = collections.defaultdict(lambda: {'scheduled': 0, 'recorded': 0, 'generated': 0,
                                             'method_failures': 0, 'service_pending': 0, 'reused': 0})
    for task in tasks:
        group = groups[task['benchmark']]
        group['scheduled'] += 1
        record = read(root / 'generation' / model / 'cases' / task['id'] / 'result.json')
        if not record:
            continue
        group['recorded'] += 1
        group['generated'] += bool(record.get('image'))
        group['reused'] += bool(record.get('cache_provenance'))
        group['method_failures'] += record.get('status') == 'method_failure'
        group['service_pending'] += record.get('status') == 'service_pending'
    write(root / 'generation' / model / 'summary.json', {'updated': time.time(), 'model': model, 'suites': dict(groups)})


def generate_teacher(plan, args, tasks):
    from api_probe import native_call, parse_answer, audit, SYSTEM, PROMPT
    from build_teacher_magicbrush_inpaint import run_code
    model = 'GPT-6.1-Sol'
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = plan['api_auth_file']
    def one(task):
        case = args.root / 'generation' / model / 'cases' / task['id']
        case.mkdir(parents=True, exist_ok=True)
        previous = read(case / 'result.json')
        if previous:
            if previous['source_sha256'] != task['source_sha256'] or previous['instruction'] != task['instruction']:
                raise ValueError('Do not overwrite a different case identity')
            return
        base = {key: task[key] for key in ['id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction']}
        base.update(model=model, protocol=plan['protocol_id'], started_at=time.time())
        cached = cache_record(Path(plan['project']), model, task)
        if cached:
            base.update(image=cached['image'], cache_provenance=cached,
                        model_call_complete=True, status='generated' if cached['image'] else 'method_failure')
            write(case / 'result.json', base)
            return
        answer = case / 'visible_answer.txt'
        if not answer.is_file():
            if (case / 'call_started.json').exists():
                raise ValueError('Started model call has no complete reply; do not replay it')
            if sha(task['image']) != task['source_sha256']:
                raise ValueError('Frozen input changed')
            write(case / 'call_started.json', {'at': time.time(), 'calls': 1, 'protocol': plan['protocol_id']})
            try:
                text, metadata = native_call(model, Path(task['image']), task['instruction'],
                                            max_output_tokens=8192, reasoning_effort='high',
                                            system_message=SYSTEM, prompt_template=PROMPT)
                answer.write_text(text)
                write(case / 'call_metadata.json', metadata)
            except Exception as exc:
                finished_length = 'Incomplete model output: length' in str(exc)
                base.update(model_call_complete=finished_length,
                            status='method_failure' if finished_length else 'service_pending',
                            error_type=type(exc).__name__, error=str(exc)[:500])
                write(case / 'result.json', base)
                return
        base['model_call_complete'] = True
        base['call_metadata'] = read(case / 'call_metadata.json')
        try:
            code = parse_answer(answer.read_text())['executable_code']
            audit(code)
            (case / 'program.py').write_text(code)
            execution = run_code(code, Path(task['image']), case / 'edited.png')
            base.update(execution=execution, image=execution.get('output'),
                        status='generated' if execution.get('output') else 'method_failure')
        except Exception as exc:
            base.update(status='method_failure', error_type=type(exc).__name__, error=str(exc)[:500])
        write(case / 'result.json', base)
        print(json.dumps({'model': model, 'case': task['id'], 'status': base['status']}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one, task) for task in tasks]):
            future.result()
            snapshot(args.root, model, tasks)


def generate_image(plan, args, tasks):
    model = 'Qwen-Image-2.1'
    missing = []
    for task in tasks:
        case = args.root / 'generation' / model / 'cases' / task['id']
        if read(case / 'result.json'):
            continue
        cached = cache_record(Path(plan['project']), model, task)
        if cached:
            write(case / 'result.json', {key: task[key] for key in ['id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction']}
                  | {'model': model, 'protocol': plan['protocol_id'], 'image': cached['image'],
                     'cache_provenance': cached, 'status': 'generated', 'model_call_complete': True})
        else:
            missing.append(task)
    snapshot(args.root, model, tasks)
    if not missing or args.stage == 'cache-only':
        return
    gate = read(args.root / 'gpu_gate_image.json')
    if (not gate or not gate['verified_idle'] or time.time() - gate['verified_at'] > 300
            or args.gpu not in gate['gpu_indices']
            or os.environ.get('ARNOLD_TRIAL_ID') != str(gate['trial_id'])):
        raise ValueError('Fresh explicitly bound idle GPU required')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    from runtime_bootstrap import configure
    configure()
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import Image
    pipe = QwenImage21Pipeline.from_pretrained(plan['qwen_image_model_view'], torch_dtype=torch.bfloat16,
                                            local_files_only=True).to('cuda')
    write(args.root / 'generation' / model / 'model_ready.json', {'at': time.time(), 'gpu': args.gpu,
          'model_revision': plan['qwen_image_revision'], 'steps': 40, 'seed': 42, 'torch': torch.__version__})
    for task in missing:
        case = args.root / 'generation' / model / 'cases' / task['id']
        case.mkdir(parents=True, exist_ok=True)
        if (case / 'call_started.json').exists():
            raise ValueError('Do not replay a started image generation')
        if sha(task['image']) != task['source_sha256']:
            raise ValueError('Frozen source changed')
        write(case / 'call_started.json', {'at': time.time(), 'calls': 1})
        with Image.open(task['image']) as image:
            source = image.convert('RGB')
        try:
            generated = pipe(prompt=task['instruction'], image=source, width=source.width,
                             height=source.height, num_inference_steps=40,
                             generator=torch.Generator('cuda').manual_seed(42)).images[0]
            path = case / 'edited_native.png'
            generated.save(path)
            record = {key: task[key] for key in ['id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction']}
            record.update(model=model, protocol=plan['protocol_id'], status='generated', image=str(path),
                          output_sha256=sha(path), model_call_complete=True, steps=40, seed=42,
                          model_revision=plan['qwen_image_revision'])
            write(case / 'result.json', record)
        except Exception as exc:
            write(case / 'result.json', {**task, 'model': model, 'status': 'service_pending',
                                        'error_type': type(exc).__name__, 'error': str(exc)[:500]})
            raise
        snapshot(args.root, model, tasks)
        print(json.dumps({'model': model, 'case': task['id'], 'status': 'generated'}), flush=True)


JUDGE_PROMPT = '''Evaluate the actual edit in Image 2 against Image 1, the source.
Instruction: {instruction}
Score instruction_adherence, preservation of unrelated content, visual_quality,
and target_extent_score from 1 to 5. Require the entire requested visible target.
No-op, wrong target, partial-object edits, and broad spill must fail. Do not reward
preservation alone when the requested edit is missing. Judge the images, not claims.
Output may have been resized to the source canvas by Lanczos for evaluation;
assess the visible quality, alignment, and preservation on that shared canvas.
Return one JSON object only: instruction_adherence, preservation, visual_quality,
target_extent_score, target_extent_complete (boolean), pass (boolean), reason.
'''


def judge(task, output, plan, root, raw_destination=None):
    from api_probe import native_call
    call = JUDGE_NATIVE_CALL or native_call
    from PIL import Image
    with Image.open(task['image']) as image:
        source = image.convert('RGB')
    with Image.open(output) as image:
        native_size, native_mode = list(image.size), image.mode
        result = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB') if image.mode == 'RGBA' else image.convert('RGB')
    if result.size != source.size:
        result = result.resize(source.size, Image.Resampling.LANCZOS)
    temporary = root / 'runtime/judge_tmp'
    temporary.mkdir(parents=True, exist_ok=True)
    completed = read(raw_destination) if raw_destination is not None else None
    if completed is not None:
        if (completed.get('source_sha256') != task['source_sha256']
                or completed.get('output_sha256') != sha(output)):
            raise ValueError('Saved judge reply belongs to another source or output')
        raw, metadata = completed['raw_reply'], completed['call_metadata']
    else:
        with tempfile.TemporaryDirectory(dir=temporary) as directory:
            src, dst = Path(directory) / 'source.png', Path(directory) / 'edited.png'
            source.save(src)
            result.save(dst)
            raw, metadata = call(plan['judge_model'], src, task['instruction'], max_output_tokens=2048,
                                   reasoning_effort='low', image_first=True,
                                   system_message='You are an impartial image-edit quality evaluator. Return JSON scores only.',
                                   prompt_template=JUDGE_PROMPT, extra_images=[('Image 2 is the edited result.', dst)])
    if raw_destination is not None:
        write(raw_destination, {'raw_reply': raw, 'call_metadata': metadata,
                               'source_sha256': task['source_sha256'], 'output_sha256': sha(output),
                               'judge_model': plan['judge_model'], 'at': time.time()})
    decoder, scores = json.JSONDecoder(), None
    for i, char in enumerate(raw):
        if char == '{':
            try:
                candidate, _ = decoder.raw_decode(raw[i:])
                if isinstance(candidate, dict) and 'instruction_adherence' in candidate:
                    scores = candidate
                    break
            except ValueError:
                pass
    keys = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
    if scores is None or any(type(scores.get(key)) not in (int, float) or not 1 <= scores[key] <= 5 for key in keys):
        raise ValueError('Invalid judge score')
    if type(scores.get('target_extent_complete')) is not bool:
        raise ValueError('Missing complete target-extent verdict')
    return {'judge': scores, 'judge_model': plan['judge_model'], 'judge_protocol': 'paper_gpt56sol_two_image_low_v3',
            'image_pass': scores['target_extent_complete'] and all(scores[key] >= 4 for key in keys),
            'mean_score': sum(scores[key] for key in keys) / 4, 'raw_reply': raw, 'call_metadata': metadata,
            'output_sha256': sha(output), 'source_sha256': task['source_sha256'],
            'alignment': {'native_output_size': native_size, 'native_output_mode': native_mode,
                          'source_size': list(source.size), 'evaluation_canvas': 'source RGB dimensions'}}


def score_once(plan, args, tasks):
    def one(model, task):
        destination = args.root / 'scores' / model / (task['id'] + '.json')
        old = read(destination)
        lock = destination.with_suffix('.started.json')
        if old:
            if old['source_sha256'] != task['source_sha256'] or old['instruction'] != task['instruction']:
                raise ValueError('Existing score is bound to another input')
            if old.get('status') != 'score_pending' or time.time() - old.get('at', time.time()) < 120:
                return
            archive = destination.parent / 'attempts' / task['id'] / str(time.time_ns())
            archive.mkdir(parents=True)
            # Keep a completed raw reply available for parsing; do not call the judge again.
            for previous in [destination, lock]:
                if previous.exists():
                    previous.replace(archive / previous.name)
        generation = read(args.root / 'generation' / model / 'cases' / task['id'] / 'result.json')
        if not generation:
            return
        if any(generation.get(k) != task[k] for k in ['id', 'source_sha256', 'instruction']):
            raise ValueError('Executed output belongs to another input')
        if generation.get('model') != model:
            raise ValueError('Executed output belongs to another model')
        record = {key: task[key] for key in ['id', 'benchmark', 'edit_type', 'source_group', 'source_sha256', 'instruction']}
        record.update(model=model, at=time.time())
        output = generation.get('image')
        if not output:
            if generation.get('model_call_complete') and generation.get('status') == 'method_failure':
                write(destination, record | {'status': 'method_failure', 'image_pass': False})
            return
        if sha(task['image']) != task['source_sha256'] or not Path(output).is_file():
            raise ValueError('Missing or changed source/output')
        suite = {'MagicBrush': 'magicbrush', 'Emu Edit': 'emu_edit', 'PIE-Bench++': 'pie_bench',
                 'GEdit-Bench': 'gedit', 'ImgEdit-Bench': 'imgedit'}.get(task['benchmark'])
        if suite:
            historical = Path(plan['project']) / 'benchmarks/five_suite_20261128/runs/paper_formal_scores_v3' / suite / model / (task['id'] + '.json')
            cached_score = read(historical)
            if (cached_score and cached_score.get('status') == 'judged'
                    and cached_score.get('judge_protocol') == 'paper_gpt56sol_two_image_low_v3'
                    and cached_score.get('source_sha256') == task['source_sha256']
                    and cached_score.get('instruction') == task['instruction']
                    and cached_score.get('output_sha256') == sha(output)
                    and cached_score.get('prompt_sha256') == hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()):
                write(destination, record | cached_score | {'score_cache_source': str(historical),
                      'score_cache_sha256': sha(historical), 'status': 'judged'})
                return
        if lock.exists():
            return  # A previous or concurrent judge call is never replayed.
        write(lock, {'at': time.time(), 'model': model, 'case': task['id'], 'calls': 1})
        try:
            write(destination, record | judge(task, output, plan, args.root,
                  destination.with_suffix('.raw.json')) | {'status': 'judged', 'output': output})
        except Exception as exc:
            write(destination, record | {'status': 'score_pending', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(one, model, task) for model in dict.fromkeys(plan['models']) for task in tasks]
        for future in as_completed(pending):
            future.result()


def main():
    global JUDGE_NATIVE_CALL
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--role', choices=['teacher', 'image', 'scorer'], required=True)
    parser.add_argument('--stage', choices=['run', 'cache-only'], default='run')
    parser.add_argument('--gpu', type=int, default=6)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--interval', type=int, default=30)
    parser.add_argument('--judge-min-interval', type=float, default=0)
    parser.add_argument('--judge-rate-limit-backoff', type=float, default=0)
    parser.add_argument('--wait-for-lifecycle', type=Path, action='append', default=[])
    args = parser.parse_args()
    plan = read(args.plan)
    args.root = Path(plan['root'])
    manifest = read(args.root / 'inputs/manifest.json')
    task_file = args.root / 'inputs/tasks.jsonl'
    if sha(task_file) != manifest['tasks_sha256'] or manifest['cases'] != plan['cases']:
        raise ValueError('Frozen screening manifest changed')
    tasks = [json.loads(line) for line in task_file.read_text().splitlines() if line.strip()]
    if len(tasks) != plan['cases'] or len({task['id'] for task in tasks}) != plan['cases']:
        raise ValueError('Unique-case denominator differs')
    os.environ['QWEN_PIXEL_API_AUTH_PATH'] = plan['api_auth_file']
    os.environ['TMPDIR'] = str(args.root / 'runtime/tmp')
    Path(os.environ['TMPDIR']).mkdir(parents=True, exist_ok=True)
    if args.role == 'teacher':
        generate_teacher(plan, args, tasks)
    elif args.role == 'image':
        generate_image(plan, args, tasks)
    else:
        from api_probe import native_call
        from qwen4_pixel.judge_pacing import JudgeRequestPacer
        JUDGE_NATIVE_CALL = JudgeRequestPacer(args.judge_min_interval, args.judge_rate_limit_backoff).wrap(native_call)
        from qwen4_pixel.scorer_transition import wait_for_previous_scorers
        wait_for_previous_scorers(args.wait_for_lifecycle)
        with (args.root / '.scorer.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('A scorer already owns this evaluation root')
            while True:
                score_once(plan, args, tasks)
                from benchmark_radar.report import build
                summary = build(plan)
                print(json.dumps({'stage': 'scorer', 'updated_at': time.time(),
                                  'complete': summary['complete']}), flush=True)
                if summary['complete']:
                    break
                time.sleep(args.interval)


if __name__ == '__main__':
    main()
