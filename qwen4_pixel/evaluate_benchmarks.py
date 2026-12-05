"""One native-token, greedy image-editing completion per frozen case."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import authorization, configure, conversation, encode, sha, write


class NativeEngine:
    """Use the official model and exact native batch input IDs on available GPUs."""
    def __init__(self, model_path, processor):
        import torch
        from transformers import AutoModelForImageTextToText
        self.processor = processor
        self.processor.tokenizer.padding_side = 'left'
        # Transformers 5.26 kernelizes from the Hub by default; keep built-in layers.
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, trust_remote_code=True, dtype=torch.bfloat16,
            device_map='balanced', attn_implementation='sdpa', use_kernels=False)
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device

    def generate(self, prompts, params, **unused):
        import torch
        batch = self.processor.apply_chat_template(
            [p['conversation'] for p in prompts], tokenize=True,
            return_dict=True, return_tensors='pt', padding=True,
            add_generation_prompt=True, tools=[], reasoning_effort='off',
            preserve_thinking=True)
        actual = [ids[mask.bool()].tolist() for ids, mask in
                  zip(batch['input_ids'], batch['attention_mask'])]
        if actual != [p['native_ids'] for p in prompts]:
            raise ValueError('Native batched input differs from the frozen per-case stream')
        width = batch['input_ids'].shape[1]
        if width + 8192 > 16384:
            raise ValueError('Frozen inference context budget exceeded')
        batch = {k: v.to(self.device) for k, v in batch.items()}
        stops = set(params.stop_token_ids)
        if self.model.config.text_config.eos_token_id is not None:
            stops.add(self.model.config.text_config.eos_token_id)
        with torch.inference_mode():
            generated = self.model.generate(**batch, do_sample=False, num_beams=1,
                max_new_tokens=8192, eos_token_id=list(stops),
                pad_token_id=self.processor.tokenizer.pad_token_id, use_cache=True)
        responses = []
        for prompt_ids, result in zip(actual, generated[:, width:].tolist()):
            end = next((i for i, token in enumerate(result) if token in stops), None)
            tokens = result[:end] if end is not None else result
            finish = 'stop' if end is not None else 'length'
            responses.append(SimpleNamespace(prompt_token_ids=prompt_ids,
                outputs=[SimpleNamespace(token_ids=tokens, finish_reason=finish)]))
        return responses


def execute(task, case, text, meta, name, backend):
    """Parse and run one saved completion in the frozen execution environment."""
    from api_probe import parse_answer, audit
    from build_teacher_magicbrush_inpaint import run_code
    record = {k: task[k] for k in ['id', 'benchmark', 'edit_type', 'instruction',
                                  'source_group', 'source_sha256']}
    completed = meta.get('finish_reason') in {'stop', 'length'}
    record.update(model=name, call_metadata=meta, backend=backend,
                  model_call_complete=completed,
                  protocol='radar_official_source_only_single_completion_8192_v1')
    if not completed:
        record.update(status='service_pending', error='Completion terminal reason is unverified',
                      finished_at=time.time())
        write(case / 'result.json', record)
        return record['status']
    try:
        if meta['truncated']:
            raise ValueError('Truncated completion')
        code = parse_answer(text)['executable_code']
        audit(code)
        (case / 'program.py').write_text(code)
        result = run_code(code, Path(task['image']), case / 'edited.png')
        output = result.get('output')
        if output:
            from PIL import Image
            with Image.open(output) as image:
                image.verify()
        record.update(parsed=True, execution=result, image=output,
                      status='generated' if output else 'method_failure')
    except OSError as exc:
        record.update(status='service_pending', error_type=type(exc).__name__,
                      error=str(exc)[:500])
    except Exception as exc:
        record.update(status='method_failure', error_type=type(exc).__name__,
                      error=str(exc)[:500])
    record['finished_at'] = time.time()
    write(case / 'result.json', record)
    return record['status']


def frozen_prompts():
    """Read the unchanged baseline literals without importing teacher dependencies."""
    import ast
    source = CODE / 'benchmarks/five_suite_20261128/api_probe.py'
    values = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {'SYSTEM', 'PROMPT'}:
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != {'SYSTEM', 'PROMPT'} or not all(isinstance(v, str) for v in values.values()):
        raise ValueError('Frozen baseline prompt literals are unavailable')
    return values['SYSTEM'], values['PROMPT']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--gpu', default='0,1,2,3,4,5,6,7')
    p.add_argument('--tensor-parallel', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--backend', choices=['transformers', 'vllm'], default='transformers')
    # A model runtime and the frozen program executor may be different interpreters.
    p.add_argument('--stage', choices=['all', 'generate', 'execute'], default='all')
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--expected-count", type=int, default=500)
    p.add_argument("--approval-plan", type=Path, required=True)
    p.add_argument("--gpu-gate", type=Path)
    args = p.parse_args()
    campaign = json.loads(args.approval_plan.read_text())
    if str(Path(args.model).resolve()) != str(Path(campaign['qwen4_model_dir']).resolve()):
        raise ValueError('Model path differs from the pinned comparison plan')
    model_receipt = json.loads((Path(args.model) / 'model_snapshot_complete.json').read_text())
    if (model_receipt.get('model_id') != 'Qwen/Qwen4-35B-A3B'
            or model_receipt.get('revision') != '849378c8db0d4537b7c6731738147378729d8920'
            or model_receipt.get('weight_shards') != 33):
        raise ValueError('Pinned model SHA-256 completion receipt required')
    if args.stage != "execute":
        if args.tensor_parallel == 4 and not campaign["gpu_policy"].get("qwen4_tp4_approved"):
            raise ValueError("Current user approval for four-GPU inference is pending")
        gate = json.loads(args.gpu_gate.read_text()) if args.gpu_gate else {}
        if not gate.get("verified_idle") or time.time() - gate.get("verified_at", 0) > 300:
            raise ValueError("Fresh verified idle GPU group required")
        if gate.get("gpu_indices") != [int(x) for x in args.gpu.split(",")]:
            raise ValueError("GPU group differs from the current resource verification")
        if os.environ.get("ARNOLD_TRIAL_ID") != str(gate.get("trial_id")):
            raise ValueError("Runtime trial differs from resource verification")
    authorization(args.project, 'zero_shot')
    configure(args.runtime)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    sys.path.insert(0, str(CODE / 'benchmarks/five_suite_20261128'))
    sys.path.insert(0, str(CODE / 'scripts'))
    SYSTEM, PROMPT = frozen_prompts()
    freeze = json.loads((args.tasks.parent / 'manifest.json').read_text())
    if sha(args.tasks) != freeze['tasks_sha256']:
        raise ValueError('Frozen validation changed')
    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    if len(tasks) != args.expected_count or len({t['id'] for t in tasks}) != args.expected_count:
        raise ValueError('Expected the frozen multi-benchmark case count')
    if args.stage == 'execute':
        if not args.output.is_dir():
            raise ValueError('Saved generation output required')
        identity = json.loads((args.output / 'eval_run.json').read_text())
        if identity['tasks_sha256'] != sha(args.tasks) or identity['case_ids'] != [t['id'] for t in tasks]:
            raise ValueError('Saved generation belongs to another task set')
        counts, completed = {}, 0
        for task in tasks:
            case = args.output / 'cases' / task['id']
            meta = json.loads((case / 'call_metadata.json').read_text())
            status = execute(task, case, (case / 'visible_answer.txt').read_text(), meta,
                             identity['name'], identity['backend'])
            counts[status] = counts.get(status, 0) + 1
            completed += 1
        write(args.output / 'generation_summary.json', {
            'name': identity['name'], 'scheduled': args.expected_count, 'recorded': completed, 'statuses': counts,
            'complete': completed == args.expected_count, 'updated': time.time(), 'backend': identity['backend'],
            'execution_complete': True, 'quality_evaluation_complete': False})
        write(args.output / 'generation_exit.json', {'exit_code': 0, 'scheduled': args.expected_count,
                                                    'stage': 'execute', 'finished_at': time.time()})
        print(json.dumps({'executed': completed, 'scheduled': args.expected_count, 'statuses': counts}), flush=True)
        return
    if args.output.exists():
        raise ValueError('Fresh evaluation output required; no repeated calls')
    args.output.mkdir(parents=True)
    from PIL import Image
    import torch
    from transformers import AutoProcessor
    import transformers
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    identity = {'name': args.name, 'backend': args.backend, 'model': args.model,
                'tasks_sha256': sha(args.tasks), 'scheduled': args.expected_count,
                'case_ids': [t['id'] for t in tasks], 'outputs_per_case': 1,
                'protocol': 'radar_official_source_only_single_completion_8192_v1',
                'native_encoder': 'Qwen4 reference token IDs',
                'reasoning_effort': 'off', 'no_target_input': True,
                'decode_policy': 'deterministic greedy', 'temperature': 0,
                'max_new_tokens': args.max_new_tokens, 'max_model_len': 16384,
                'image_max_pixels': 262144, 'transformers_version': transformers.__version__,
                'tensor_parallel': args.tensor_parallel if args.backend == 'vllm' else None,
                'placement_strategy': 'tensor_parallel' if args.backend == 'vllm' else 'balanced_model_parallel',
                'visible_gpu_count': len(args.gpu.split(',')), 'script_sha256': sha(__file__),
                'stage': args.stage, 'python': sys.version.split()[0]}
    write(args.output / 'eval_run.json', identity)
    if args.backend == 'transformers':
        engine = NativeEngine(args.model, processor)
        sampling = SimpleNamespace(stop_token_ids=[processor.tokenizer.convert_tokens_to_ids('<|im_end|>')])
    else:
        from vllm import LLM, SamplingParams
        engine = LLM(model=args.model, trust_remote_code=True, dtype='bfloat16',
                 tensor_parallel_size=args.tensor_parallel, max_model_len=16384,
                 gpu_memory_utilization=.90, max_num_seqs=args.batch_size,
                 max_num_batched_tokens=4096, enforce_eager=True,
                 kv_cache_dtype='auto', attention_config={'indexer_kv_dtype': 'bf16'},
                 enable_prefix_caching=True,
                 limit_mm_per_prompt={'image': 1, 'video': 0},
                 mm_processor_kwargs={'size': {'shortest_edge': 262144,
                                              'longest_edge': 262144}},
                 generation_config='vllm', seed=42)
        sampling = SamplingParams(temperature=0, top_p=1, max_tokens=args.max_new_tokens, n=1,
            seed=42, stop_token_ids=[processor.tokenizer.convert_tokens_to_ids('<|im_end|>')],
            skip_special_tokens=False)
    write(args.output / 'model_ready.json', {**identity, 'ready_at': time.time()})
    eos = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    counts = {}
    completed = 0
    for start in range(0, len(tasks), args.batch_size):
        group = tasks[start:start + args.batch_size]
        prompts, natives, images = [], [], []
        for task in group:
            if sha(task['image']) != task['source_sha256']:
                raise ValueError('Frozen source changed')
            case = args.output / 'cases' / task['id']
            case.mkdir(parents=True)
            row = {'id': task['id'], 'image': task['image'], 'system': SYSTEM,
                   'instruction': PROMPT.format(instruction=task['instruction'])}
            native = encode(processor, row)
            token_ids = processor.apply_chat_template(
                conversation(row), tokenize=True, return_dict=False,
                add_generation_prompt=True, tools=[], reasoning_effort='off',
                preserve_thinking=True)
            with Image.open(task['image']) as source:
                image = source.convert('RGB')
            images.append(image)
            natives.append(native['input_ids'][0].tolist())
            prompts.append({'prompt_token_ids': token_ids,
                            'multi_modal_data': {'image': image},
                            'conversation': conversation(row), 'native_ids': natives[-1]})
            write(case / 'input_identity.json', {
                'native_expanded_input_tokens': len(natives[-1]),
                'native_input_sha256': sha(task['image']),
                'unexpanded_prompt_token_ids': token_ids})
            write(case / 'call_started.json', {'at': time.time(), 'calls': 1})
        submitted = prompts if args.backend == 'transformers' else [
            {k: p[k] for k in ['prompt_token_ids','multi_modal_data']} for p in prompts]
        responses = engine.generate(submitted, sampling, use_tqdm=False)
        for task, native, response in zip(group, natives, responses):
            case = args.output / 'cases' / task['id']
            if len(response.outputs) != 1:
                raise ValueError('Single completion contract violated')
            answer = response.outputs[0]
            text = processor.tokenizer.decode(answer.token_ids, skip_special_tokens=True)
            (case / 'visible_answer.txt').write_text(text)
            write(case / 'raw_token_ids.json', answer.token_ids)
            if list(response.prompt_token_ids) != native:
                write(case / 'input_mismatch.json', {'actual': response.prompt_token_ids,
                                                     'expected': native})
                raise ValueError('vLLM and native Qwen4 multimodal token IDs differ')
            meta = {'input_tokens': len(native), 'output_tokens': len(answer.token_ids),
                    'truncated': answer.finish_reason == 'length',
                    'finish_reason': answer.finish_reason, 'backend': args.backend}
            write(case / 'call_metadata.json', meta)
            completed += 1
            if args.stage == 'generate':
                write(case / 'pending_execution.json', {'at': time.time()})
                continue
            status = execute(task, case, text, meta, args.name, args.backend)
            counts[status] = counts.get(status, 0) + 1
        for image in images:
            image.close()
        write(args.output / 'generation_summary.json', {
            'name': args.name, 'scheduled': args.expected_count, 'recorded': completed, 'statuses': counts,
            'complete': completed == args.expected_count, 'updated': time.time(), 'backend': args.backend,
            'execution_pending': args.stage == 'generate', 'quality_evaluation_complete': False})
        print(json.dumps({'completed': completed, 'scheduled': args.expected_count, 'statuses': counts}), flush=True)
    if args.backend == 'vllm':
        # Engine releases differ between vLLM releases; exit also closes them.
        core = getattr(getattr(engine, 'llm_engine', None), 'engine_core', None)
        shutdown = getattr(core, 'shutdown', None)
        if shutdown is not None:
            try:
                shutdown(timeout=30)
            except TypeError:
                shutdown()
    write(args.output / 'generation_exit.json', {'exit_code': 0, 'scheduled': args.expected_count,
                                                'stage': args.stage, 'finished_at': time.time()})


if __name__ == '__main__':
    main()
