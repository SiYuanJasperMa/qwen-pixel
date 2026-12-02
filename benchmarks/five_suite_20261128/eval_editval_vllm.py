"""Single greedy completion per frozen case, with an independent vLLM identity."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--adapter')
    p.add_argument('--name', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpu', default='2')
    p.add_argument('--tensor-parallel', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--tasks', type=Path)
    p.add_argument('--decode-graphs', action='store_true')
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['QWEN_PIXEL_PROJECT'] = str(args.project)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:False'
    for key, folder in {'TMPDIR':'tmp', 'HF_HOME':'hf_cache', 'XDG_CACHE_HOME':'vllm_cache',
                        'VLLM_CACHE_ROOT':'vllm_cache', 'TORCH_HOME':'torch_cache',
                        'TRITON_CACHE_DIR':'vllm_triton_cache', 'TORCHINDUCTOR_CACHE_DIR':'vllm_inductor_cache',
                        'QWEN_PIXEL_EXEC_SLOT_DIR':'execution_slots'}.items():
        path = base / 'runtime' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    from api_probe import SYSTEM, PROMPT, parse_answer, audit
    from build_teacher_magicbrush_inpaint import run_code
    from pixel.oneshot_io import prompt_text
    from pixel.adapter_identity import validate_adapter_base
    from PIL import Image
    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import vllm
    tasks_path = args.tasks or base / 'inputs/editval200_v1/tasks.jsonl'
    freeze = json.loads((tasks_path.parent / 'manifest.json').read_text())
    if sha(tasks_path) != freeze['tasks_sha256']:
        raise ValueError('Frozen validation tasks changed')
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate validation case IDs')
    if args.limit:
        tasks = tasks[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    adapter_identity = validate_adapter_base(args.adapter, args.model) if args.adapter else None
    identity = {'name':args.name, 'backend':'vllm', 'model':args.model, 'adapter':args.adapter,
        'adapter_identity':adapter_identity,
        'adapter_sha256':sha(Path(args.adapter) / 'adapter_model.safetensors') if args.adapter else None,
        'tasks_sha256':sha(tasks_path), 'scheduled':len(tasks), 'case_ids':[t['id'] for t in tasks],
        'protocol':'editval_source_first_single_completion_v1', 'outputs_per_case':1,
        'prompt_sha256':hashlib.sha256((SYSTEM+'\n'+PROMPT).encode()).hexdigest(),
        'script_sha256':sha(__file__), 'max_new_tokens':6144, 'max_model_len':16384,
        'image_max_pixels':262144, 'no_target_input':True, 'generation_only':True,
        'decode_policy':'deterministic greedy', 'temperature':0, 'seed':42,
        'vllm_version':vllm.__version__, 'torch_version':str(torch.__version__),
        'batch_size':args.batch_size, 'tensor_parallel':args.tensor_parallel,
        'cudagraph_mode':'FULL_DECODE_ONLY' if args.decode_graphs else 'NONE',
        'scope':'engineering_canary' if args.limit else 'validation_comparison'}
    if (args.out / 'eval_run.json').exists() and json.loads((args.out / 'eval_run.json').read_text()) != identity:
        raise ValueError('Existing evaluation identity differs')
    write(args.out / 'eval_run.json', identity)
    processor_path = args.adapter if args.adapter and (Path(args.adapter) / 'processor_config.json').exists() else args.model
    processor = AutoProcessor.from_pretrained(processor_path)
    processor.image_processor.size = {'shortest_edge':262144, 'longest_edge':262144}
    eos = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    engine = LLM(model=args.model, tokenizer=processor_path, dtype='bfloat16',
        tensor_parallel_size=args.tensor_parallel, max_model_len=16384,
        max_num_seqs=args.batch_size, max_num_batched_tokens=4096,
        gpu_memory_utilization=.92, enforce_eager=not args.decode_graphs, enable_sleep_mode=False,
        enable_lora=bool(args.adapter), max_lora_rank=16, max_loras=1,
        limit_mm_per_prompt={'image':1, 'video':0},
        mm_processor_kwargs={'size':{'shortest_edge':262144, 'longest_edge':262144}},
        generation_config='vllm', seed=42, disable_log_stats=False,
        compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY',
            'cudagraph_capture_sizes':list(range(1,args.batch_size+1)),
            'max_cudagraph_capture_size':args.batch_size} if args.decode_graphs else None,
        kernel_config={'enable_jit_warmup':False})
    write(args.out / 'model_ready.json', {**identity, 'ready_at':time.time()})
    request = LoRARequest('lora-epoch1', 1, args.adapter) if args.adapter else None
    params = SamplingParams(temperature=0, top_p=1, max_tokens=6144,
        stop_token_ids=[eos], skip_special_tokens=True, seed=42)

    def execute(task):
        case = args.out / 'cases' / task['id']
        if (case / 'result.json').exists():
            return json.loads((case / 'result.json').read_text())
        record = {k:task[k] for k in ['id','benchmark','edit_type','instruction','source_group','source_sha256']}
        record.update(model=args.name, started_at=time.time(), backend='vllm')
        try:
            text = (case / 'visible_answer.txt').read_text()
            meta = json.loads((case / 'call_metadata.json').read_text())
            record['call_metadata'] = meta
            if meta['truncated']:
                raise ValueError('Truncated completion')
            code = parse_answer(text)['executable_code']
            audit(code)
            (case / 'program.py').write_text(code)
            result = run_code(code, Path(task['image']), case / 'edited.png')
            record.update(parsed=True, execution=result, image=result.get('output'), status=result['status'])
            if record.get('image'):
                record['status'] = 'generated_pending_score'
        except Exception as exc:
            record.update(status='method_or_service_error', error_type=type(exc).__name__, error=str(exc)[:500])
        record['finished_at'] = time.time()
        write(case / 'result.json', record)
        return record

    def snapshot():
        records = [json.loads(p.read_text()) for p in (args.out / 'cases').glob('*/result.json')]
        counts = {s:sum(r['status']==s for r in records) for s in sorted({r['status'] for r in records})}
        write(args.out / 'generation_summary.json', {'name':args.name, 'scheduled':len(tasks),
            'recorded':len(records), 'statuses':counts, 'complete':len(records)==len(tasks),
            'updated':time.time(), 'backend':'vllm', 'quality_evaluation_complete':False})
        print(json.dumps({'generation_progress':len(records),'scheduled':len(tasks),'statuses':counts}), flush=True)

    pending = []
    for task in tasks:
        case = args.out / 'cases' / task['id']
        case.mkdir(parents=True, exist_ok=True)
        if sha(task['image']) != task['source_sha256']:
            raise ValueError('Source image changed')
        if (case / 'result.json').exists():
            old = json.loads((case / 'result.json').read_text())
            if old['source_sha256'] != task['source_sha256'] or old['instruction'] != task['instruction']:
                raise ValueError('Existing answer does not match case')
        elif (case / 'visible_answer.txt').exists() and (case / 'call_metadata.json').exists():
            execute(task)
        elif (case / 'call_started.json').exists():
            raise RuntimeError('Interrupted call has unknown outcome; do not repeat completion')
        else:
            pending.append(task)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,len(pending),args.batch_size):
            group = pending[offset:offset+args.batch_size]
            prompts = []
            images = []
            for task in group:
                row={'image':task['image'],'system':SYSTEM,'instruction':PROMPT.format(instruction=task['instruction'])}
                with Image.open(task['image']) as image:
                    source=image.convert('RGB')
                images.append(source)
                text=prompt_text(processor,row)
                native=processor(text=[text],images=[source],return_tensors='pt')
                write(args.out/'cases'/task['id']/'input_identity.json', {
                    'hf_input_tokens':int(native['input_ids'].shape[1]),
                    'hf_input_ids_sha256':hashlib.sha256(native['input_ids'].numpy().tobytes()).hexdigest(),
                    'chat_prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'image_grid_thw':native['image_grid_thw'].tolist()})
                prompts.append({'prompt':text,'multi_modal_data':{'image':source}})
                write(args.out/'cases'/task['id']/'call_started.json', {'at':time.time(),'calls':1})
            responses=engine.generate(prompts,params,lora_request=request,use_tqdm=False)
            for task,response in zip(group,responses):
                if len(response.outputs)!=1:
                    raise ValueError('Single completion contract violated')
                completion=response.outputs[0]
                case=args.out/'cases'/task['id']
                (case/'visible_answer.txt').write_text(completion.text)
                native=json.loads((case/'input_identity.json').read_text())
                actual_prompt=response.prompt_token_ids
                if len(actual_prompt)!=native['hf_input_tokens'] or hashlib.sha256(torch.tensor(actual_prompt,dtype=torch.int64).numpy().tobytes()).hexdigest()!=native['hf_input_ids_sha256']:
                    write(case/'input_mismatch.json',{'vllm_input_tokens':len(actual_prompt),'native':native})
                    raise ValueError('vLLM multimodal input tokenization differs from native frozen protocol')
                write(case/'call_metadata.json', {'input_tokens':len(actual_prompt),
                    'output_tokens':len(completion.token_ids),'truncated':completion.finish_reason=='length',
                    'finish_reason':completion.finish_reason,'stop_reason':completion.stop_reason,'backend':'vllm'})
            list(pool.map(execute,group))
            snapshot()
            for source in images:
                source.close()
    snapshot()
    engine.llm_engine.engine_core.shutdown(timeout=30)
    write(args.out/'generation_exit.json', {'exit_code':0,'scheduled':len(tasks),'finished_at':time.time()})


if __name__=='__main__':
    main()
