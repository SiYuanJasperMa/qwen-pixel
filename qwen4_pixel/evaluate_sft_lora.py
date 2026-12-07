"""Evaluate a LoRA-fine-tuned Qwen4 checkpoint on the frozen radar cohort with vLLM.

The pinned base evaluator refuses any model path other than the pretrained snapshot, so
fine-tuned checkpoints are exported to a PEFT adapter, merged into a copy of the base
weights, and generated with the same vLLM configuration, prompts and greedy protocol.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'scripts'))
sys.path.insert(0, str(CODE / 'benchmarks/five_suite_20261128'))
from qwen4_pixel.io import configure, conversation, encode, sha, write  # noqa: E402
from qwen4_pixel.continuous_generation import completions  # noqa: E402
from qwen4_pixel.evaluate_benchmarks import execute, frozen_prompts  # noqa: E402

PROTOCOL = 'radar_official_source_only_single_completion_8192_v1'


def export(args):
    """Convert the sharded FSDP2 LoRA checkpoint into a standard PEFT adapter directory."""
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    reader = dcp.FileSystemReader(args.checkpoint)
    metadata = reader.read_metadata()
    state = {}
    for key, meta in metadata.state_dict_metadata.items():
        if not key.endswith(('.lora_A.weight', '.lora_B.weight')):
            raise ValueError('Unexpected tensor in the LoRA checkpoint: ' + key)
        state[key] = torch.empty(tuple(meta.size), dtype=meta.properties.dtype)
    dcp.load(state, storage_reader=reader)
    tensors, targets, ranks = {}, set(), set()
    for key, value in state.items():
        if not key.startswith('model.base_model.'):
            raise ValueError('Unexpected checkpoint prefix: ' + key)
        name = key[len('model.'):]
        tensors[name] = value.contiguous()
        targets.add(name.split('.')[-3])
        if name.endswith('lora_A.weight'):
            ranks.add(value.shape[0])
    if len(ranks) != 1:
        raise ValueError('Inconsistent LoRA ranks in one checkpoint')
    args.adapter.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.adapter / 'adapter_model.safetensors'))
    config = {'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': ranks.pop(), 'lora_alpha': args.lora_alpha,
              'lora_dropout': 0.0, 'bias': 'none', 'init_lora_weights': True, 'inference_mode': True,
              'target_modules': sorted(targets), 'modules_to_save': None}
    write(args.adapter / 'adapter_config.json', config)
    receipt = {'source_checkpoint': str(args.checkpoint), 'tensors': len(tensors),
               'parameters': sum(v.numel() for v in tensors.values()), 'config': config,
               'adapter_sha256': sha(args.adapter / 'adapter_model.safetensors'), 'exported_at': time.time()}
    write(args.adapter / 'export_receipt.json', receipt)
    print(json.dumps({'stage': 'export', **receipt}), flush=True)


def merge(args):
    """Merge the adapter into a float32 copy of the base model and save BF16 weights."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Fresh merged-model directory required')
    args.output.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32, trust_remote_code=True)
    peft = PeftModel.from_pretrained(model, args.adapter)
    merged = peft.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    for path in args.model.iterdir():
        if path.is_file() and path.suffix != '.safetensors' and not path.name.startswith('model-'):
            shutil.copy2(path, args.output / path.name)
    merged.save_pretrained(args.output, max_shard_size='4GB', safe_serialization=True)
    AutoProcessor.from_pretrained(args.model, trust_remote_code=True).save_pretrained(args.output)
    files = sorted(p for p in args.output.iterdir() if p.suffix == '.safetensors')
    receipt = {'base_model': str(args.model), 'adapter': str(args.adapter), 'merge_dtype': 'float32',
               'saved_dtype': 'bfloat16', 'weight_files': len(files),
               'weight_bytes': sum(p.stat().st_size for p in files), 'merged_at': time.time()}
    write(args.output / 'merge_receipt.json', receipt)
    print(json.dumps({'stage': 'merge', **receipt}), flush=True)


def generate(args):
    """Greedy single completion per frozen task with the pinned vLLM configuration."""
    if args.max_new_tokens != 8192:
        raise ValueError('The frozen single-call output budget must remain 8192 tokens')
    configure(args.runtime)
    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    if len(tasks) != args.expected_count or len({t['id'] for t in tasks}) != args.expected_count:
        raise ValueError('Frozen task cohort changed')
    if args.output.exists():
        raise ValueError('Fresh generation output required')
    args.output.mkdir(parents=True)
    from PIL import Image
    import transformers
    from transformers import AutoProcessor
    model_path = str(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    identity = {'name': args.name, 'backend': 'vllm', 'model': model_path, 'tasks_sha256': sha(args.tasks),
                'scheduled': args.expected_count, 'case_ids': [t['id'] for t in tasks], 'outputs_per_case': 1,
                'protocol': PROTOCOL, 'native_encoder': 'Qwen4 reference token IDs', 'reasoning_effort': 'off',
                'no_target_input': True, 'decode_policy': 'deterministic greedy', 'temperature': 0,
                'max_new_tokens': args.max_new_tokens, 'max_model_len': 16384, 'image_max_pixels': 262144,
                'transformers_version': transformers.__version__, 'tensor_parallel': args.tensor_parallel,
                'placement_strategy': 'tensor_parallel', 'visible_gpu_count': args.tensor_parallel,
                'gpu_memory_utilization': args.gpu_memory_utilization,
                'kv_cache_memory_bytes': args.kv_cache_memory_bytes,
                'enforce_eager': args.enforce_eager, 'batch_size': args.batch_size,
                'continuous_batching': args.continuous_batching, 'max_num_seqs': args.batch_size,
                'script_sha256': sha(__file__), 'stage': 'generate', 'python': sys.version.split()[0],
                'merge_receipt': json.loads((args.model / 'merge_receipt.json').read_text())}
    write(args.output / 'eval_run.json', identity)
    from vllm import LLM, SamplingParams
    engine = LLM(model=model_path, trust_remote_code=True, dtype='bfloat16',
                 tensor_parallel_size=args.tensor_parallel, max_model_len=16384,
                 gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_size,
                 kv_cache_memory_bytes=args.kv_cache_memory_bytes,
                 max_num_batched_tokens=4096, enforce_eager=args.enforce_eager,
                 compilation_config={'use_breakable_cudagraph': True} if not args.enforce_eager else None,
                 kv_cache_dtype='auto', attention_config={'indexer_kv_dtype': 'bf16'},
                 enable_prefix_caching=True,
                 limit_mm_per_prompt={'image': 1, 'video': 0},
                 mm_processor_kwargs={'size': {'shortest_edge': 262144, 'longest_edge': 262144}},
                 generation_config='vllm', seed=42)
    sampling = SamplingParams(temperature=0, top_p=1, max_tokens=args.max_new_tokens, n=1,
                              seed=42, stop_token_ids=[processor.tokenizer.convert_tokens_to_ids('<|im_end|>')],
                              skip_special_tokens=False)
    config = getattr(engine.llm_engine, 'vllm_config', None)
    compilation = getattr(config, 'compilation_config', None)
    write(args.output / 'model_ready.json', {**identity, 'ready_at': time.time(),
          'effective_cudagraph_mode': str(getattr(compilation, 'cudagraph_mode', 'unknown')),
          'effective_breakable_cudagraph': getattr(compilation, 'use_breakable_cudagraph', None)})
    SYSTEM, PROMPT = frozen_prompts()
    completed, started = 0, time.time()
    first_result = None
    total_output_tokens = 0
    group_size = len(tasks) if args.continuous_batching else args.batch_size
    for start in range(0, len(tasks), group_size):
        group = tasks[start:start + group_size]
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
                conversation(row), tokenize=True, return_dict=False, add_generation_prompt=True,
                tools=[], reasoning_effort='off', preserve_thinking=True)
            with Image.open(task['image']) as source:
                image = source.convert('RGB')
            images.append(image)
            natives.append(native['input_ids'][0].tolist())
            prompts.append({'prompt_token_ids': token_ids, 'multi_modal_data': {'image': image}})
            write(case / 'input_identity.json', {'native_expanded_input_tokens': len(natives[-1]),
                                                 'native_input_sha256': sha(task['image']),
                                                 'unexpanded_prompt_token_ids': token_ids})
            write(case / 'call_started.json', {'at': time.time(), 'calls': 1})
        items = list(zip(group, natives))
        def queued(bindings):
            at = time.time()
            write(args.output / 'request_bindings.json', {
                'at': at, 'requests': {rid: item[0]['id'] for rid, item in bindings.items()},
                'max_num_seqs': args.batch_size, 'continuous_batching': True})
            print(json.dumps({'queued': len(bindings), 'max_num_seqs': args.batch_size,
                              'elapsed_seconds': round(at - started, 3)}), flush=True)
        if args.continuous_batching:
            responses = completions(engine, prompts, sampling, items, queued)
        else:
            outputs = engine.generate(prompts, sampling, use_tqdm=False)
            if len(outputs) != len(items):
                raise ValueError('vLLM returned an incomplete batch')
            responses = zip(items, outputs)
        try:
            for (task, native), response in responses:
                case = args.output / 'cases' / task['id']
                if len(response.outputs) != 1:
                    raise ValueError('Single completion contract violated')
                answer = response.outputs[0]
                text = processor.tokenizer.decode(answer.token_ids, skip_special_tokens=True)
                (case / 'visible_answer.txt').write_text(text)
                write(case / 'raw_token_ids.json', list(answer.token_ids))
                if list(response.prompt_token_ids) != native:
                    write(case / 'input_mismatch.json', {'actual': response.prompt_token_ids, 'expected': native})
                    raise ValueError('vLLM and native Qwen4 multimodal token IDs differ')
                elapsed = time.time() - started
                if first_result is None:
                    first_result = elapsed
                meta = {'input_tokens': len(native), 'output_tokens': len(answer.token_ids),
                        'truncated': answer.finish_reason == 'length', 'finish_reason': answer.finish_reason,
                        'backend': 'vllm', 'request_id': response.request_id,
                        'completed_at': time.time(), 'completion_order': completed + 1}
                write(case / 'call_metadata.json', meta)
                total_output_tokens += len(answer.token_ids)
                completed += 1
                write(args.output / 'generation_summary.json', {
                    'name': args.name, 'scheduled': args.expected_count, 'recorded': completed, 'statuses': {},
                    'complete': completed == args.expected_count, 'updated_at': time.time(), 'backend': 'vllm',
                    'execution_pending': True, 'quality_evaluation_complete': False,
                    'elapsed_seconds': time.time() - started, 'first_result_seconds': first_result,
                    'output_tokens': total_output_tokens, 'continuous_batching': args.continuous_batching})
                print(json.dumps({'completed': completed, 'scheduled': args.expected_count,
                                  'elapsed_seconds': round(time.time() - started, 3),
                                  'output_tokens': total_output_tokens}), flush=True)
        finally:
            for image in images:
                image.close()
    core = getattr(getattr(engine, 'llm_engine', None), 'engine_core', None)
    shutdown = getattr(core, 'shutdown', None)
    if shutdown is not None:
        try:
            shutdown(timeout=30)
        except TypeError:
            shutdown()
    write(args.output / 'generation_exit.json', {'exit_code': 0, 'scheduled': args.expected_count,
                                                 'stage': 'generate', 'finished_at': time.time()})


def run_execute(args):
    """Parse and run each saved completion in the frozen CPU execution environment."""
    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    identity = json.loads((args.output / 'eval_run.json').read_text())
    if identity['tasks_sha256'] != sha(args.tasks) or identity['case_ids'] != [t['id'] for t in tasks]:
        raise ValueError('Saved generation belongs to another task set')
    counts = {}
    for task in tasks:
        case = args.output / 'cases' / task['id']
        meta = json.loads((case / 'call_metadata.json').read_text())
        status = execute(task, case, (case / 'visible_answer.txt').read_text(), meta, identity['name'], 'vllm')
        counts[status] = counts.get(status, 0) + 1
    write(args.output / 'generation_summary.json', {
        'name': identity['name'], 'scheduled': len(tasks), 'recorded': len(tasks), 'statuses': counts,
        'complete': True, 'updated_at': time.time(), 'backend': 'vllm', 'execution_complete': True,
        'quality_evaluation_complete': False})
    write(args.output / 'generation_exit.json', {'exit_code': 0, 'scheduled': len(tasks),
                                                'stage': 'execute', 'finished_at': time.time()})
    print(json.dumps({'executed': len(tasks), 'statuses': counts}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['export', 'merge', 'generate', 'execute'], required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--lora-alpha', type=float)
    p.add_argument('--model', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--name')
    p.add_argument('--tasks', type=Path)
    p.add_argument('--runtime', type=Path)
    p.add_argument('--tensor-parallel', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--enforce-eager', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--continuous-batching', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--max-new-tokens', type=int, default=8192)
    p.add_argument('--expected-count', type=int, default=500)
    p.add_argument('--gpu-memory-utilization', type=float, default=.90)
    p.add_argument('--kv-cache-memory-bytes', type=int, default=None,
                   help='Use a fixed KV cache budget when shared GPU allocations change during profiling')
    args = p.parse_args()
    {'export': export, 'merge': merge, 'generate': generate, 'execute': run_execute}[args.stage](args)


if __name__ == '__main__':
    main()
