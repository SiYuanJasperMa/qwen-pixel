"""One completion per frozen EditVal case; common image scoring, resumable receipts."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SCRIPT_BASE = Path(__file__).resolve().parent
ROOT = SCRIPT_BASE.parents[1]
BASE = Path(os.environ['QWEN_PIXEL_PROJECT'])/'benchmarks/five_suite_20261128' if os.environ.get('QWEN_PIXEL_PROJECT') else SCRIPT_BASE
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'train'))


def atomic(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temp, path)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['teacher', 'local', 'image-score'], required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--model')
    p.add_argument('--adapter')
    p.add_argument('--gpu', type=int)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--tasks', default=str(BASE / 'inputs/editval200_v1/tasks.jsonl'))
    p.add_argument('--out', required=True)
    p.add_argument('--image-out')
    p.add_argument('--wait-seconds', type=int, default=7200)
    p.add_argument('--generation-only', action='store_true')
    args = p.parse_args()
    deadline = time.time() + args.wait_seconds
    tasks_path = Path(args.tasks)
    while not tasks_path.exists() or not (tasks_path.parent / 'manifest.json').exists():
        if time.time() > deadline: raise TimeoutError('EditVal preparation not complete')
        time.sleep(20)
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        os.environ['LOCAL_RANK'] = '0'
    if args.backend == 'local':
        os.environ['QWEN_PIXEL_RUNTIME_ROOT']=str(BASE)
        from runtime_bootstrap import configure
        configure()
        # Bind model/serialization/decoder modules to this fixed code checkout
        # before compatibility teacher modules add workspace search paths.
        from run_pixel_sft import load
        from pixel.oneshot_io import encode_oneshot
        from pixel.decoding import configure_decoding, DecodePolicyModel
    from api_probe import native_call, parse_answer, audit, SYSTEM, PROMPT
    from pixel.teacher_api import make_client, judge_edit
    from build_teacher_magicbrush_inpaint import run_code
    tasks = [json.loads(l) for l in tasks_path.read_text().splitlines() if l.strip()]
    freeze = json.loads((tasks_path.parent / 'manifest.json').read_text())
    if sha(tasks_path) != freeze['tasks_sha256']: raise ValueError('EditVal manifest changed')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    identity = {'name': args.name, 'backend': args.backend, 'model': args.model,
                'adapter': args.adapter, 'tasks_sha256': sha(tasks_path), 'scheduled': len(tasks),
                'protocol': 'editval_source_first_single_completion_v1',
                'prompt_sha256': hashlib.sha256((SYSTEM+'\n'+PROMPT).encode()).hexdigest(),
                'script_sha256': sha(__file__), 'max_new_tokens': 6144,
                'image_max_pixels': 262144 if args.backend == 'local' else 'provider native preprocessing',
                'judge': 'GPT-5.5; full_visible_target_v1 + aligned_rgb_delta_v1',
                'strict_image_pass': 'all four grades >=4 and full target extent',
                'no_target_input': True, 'outputs_per_case': 1}
    identity['generation_only']=args.generation_only
    if args.adapter: identity['adapter_sha256'] = sha(Path(args.adapter) / 'adapter_model.safetensors')
    path = out / 'eval_run.json'
    if path.exists() and json.loads(path.read_text()) != identity: raise ValueError('Output identity changed')
    atomic(path, identity)
    client = None if args.generation_only else make_client()
    model = processor = None
    if args.backend == 'local':
        import torch
        from types import SimpleNamespace
        from run_pixel_sft import load
        from pixel.decoding import configure_decoding, DecodePolicyModel
        from pixel.oneshot_io import encode_oneshot
        configure_decoding('deterministic')
        model, processor = load(SimpleNamespace(model=args.model, adapter=args.adapter,
                                mode='generate', image_max_pixels=262144))
        model = DecodePolicyModel(model, 'deterministic')
        identity['decode_policy'] = 'deterministic greedy'
        atomic(out / 'model_ready.json', identity)
    def one(task):
        case = out / 'cases' / task['id']; case.mkdir(parents=True, exist_ok=True)
        result_path = case / 'result.json'
        if result_path.exists():
            old = json.loads(result_path.read_text())
            if old['source_sha256'] != task['source_sha256'] or old['instruction'] != task['instruction']:
                raise ValueError('Existing result differs from frozen case')
            return old
        record = {'id': task['id'], 'benchmark': task['benchmark'], 'edit_type': task['edit_type'],
                  'instruction': task['instruction'], 'source_group': task['source_group'],
                  'source_sha256': task['source_sha256'], 'started_at': time.time(), 'model': args.name}
        source = Path(task['image'])
        if sha(source) != task['source_sha256']: raise ValueError('Frozen source changed')
        answer_path = case / 'visible_answer.txt'
        try:
            if args.backend == 'image-score':
                generated_path = Path(args.image_out) / 'cases' / task['id'] / 'result.json'
                while not generated_path.exists():
                    if time.time() > deadline: raise TimeoutError('Image baseline did not finish')
                    time.sleep(10)
                generated = json.loads(generated_path.read_text())
                if generated['source_sha256'] != task['source_sha256'] or generated['instruction'] != task['instruction']:
                    raise ValueError('Image baseline input mismatch')
                record['image'] = generated.get('image')
                record['generation_identity'] = generated.get('identity')
                record['status'] = generated['status']
            else:
                # A persisted completion is consumed once even if the scoring process was interrupted.
                if answer_path.exists():
                    text = answer_path.read_text()
                elif args.backend == 'teacher':
                    text, info = native_call(args.model, source, task['instruction'], max_output_tokens=6144,
                                            image_first=True, system_message=SYSTEM, prompt_template=PROMPT)
                    answer_path.write_text(text)
                    atomic(case / 'call_metadata.json', info)
                else:
                    row = {'id': task['id'], 'image': str(source), 'system': SYSTEM,
                           'instruction': PROMPT.format(instruction=task['instruction'])}
                    inputs = encode_oneshot(processor, row, model.device)
                    eos = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, max_new_tokens=6144, do_sample=False,
                            eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id)[0, inputs['input_ids'].shape[1]:]
                    text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
                    answer_path.write_text(text)
                    meta = {'input_tokens': int(inputs['input_ids'].shape[1]), 'output_tokens': int(tokens.numel()),
                            'truncated': not tokens.numel() or int(tokens[-1]) != eos}
                    atomic(case / 'call_metadata.json', meta)
                metadata_path = case / 'call_metadata.json'
                if metadata_path.exists():
                    record['call_metadata'] = json.loads(metadata_path.read_text())
                    if record['call_metadata'].get('truncated'): raise ValueError('Truncated completion')
                code = parse_answer(text)['executable_code']
                audit(code)
                (case / 'program.py').write_text(code)
                execution = run_code(code, source, case / 'edited.png')
                record.update(parsed=True, execution=execution, image=execution.get('output'), status=execution['status'])
            if record.get('image'):
                if args.generation_only:
                    record['status']='generated_pending_score'
                else:
                    judgment = judge_edit(client, str(source), record['image'], task['instruction'], strict_extent=True)
                    fields = ['instruction_adherence','preservation','visual_quality','target_extent_score']
                    record.update(judge=judgment, status='judged', mean_score=sum(judgment[k] for k in fields)/4,
                                  image_pass=all(judgment[k] >= 4 for k in fields) and judgment.get('target_extent_complete') is True)
        except Exception as exc:
            record.update(status='judge_pending' if record.get('image') else 'method_or_service_error',
                          error_type=type(exc).__name__, error=str(exc)[:500])
        record['finished_at'] = time.time()
        atomic(result_path, record)
        print(json.dumps({'model': args.name, 'case': task['id'], 'status': record['status'],
                          'image_pass': record.get('image_pass')}), flush=True)
        return record
    def snapshot():
        rows = [json.loads(p.read_text()) for p in (out / 'cases').glob('*/result.json')]
        judged = [r for r in rows if r.get('status') == 'judged']
        failed = [r for r in rows if r.get('status') not in ('judged','judge_pending')]
        passes = sum(r.get('image_pass') is True for r in judged)
        atomic(out / 'summary.json', {'name': args.name, 'tasks_sha256': identity['tasks_sha256'],
            'scheduled': len(tasks), 'recorded': len(rows), 'judged': len(judged), 'image_pass': passes,
            'judge_pending': sum(r.get('status') == 'judge_pending' for r in rows),
            'errors': len(failed), 'overall_pass_rate': passes/len(tasks) if len(judged) == len(tasks) else None,
            'mean_score_on_judged': sum(r['mean_score'] for r in judged)/len(judged) if judged else None,
            'updated': time.time(), 'final_comparison_ready': len(judged) == len(tasks)})
    if args.backend == 'local':
        for task in tasks: one(task); snapshot()
    else:
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(one, task) for task in tasks]): future.result(); snapshot()
    snapshot()


if __name__ == '__main__': main()
