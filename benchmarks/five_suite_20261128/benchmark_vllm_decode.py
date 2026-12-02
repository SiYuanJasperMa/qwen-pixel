"""Fixed-length speed canary using training images, never benchmark scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', required=True); p.add_argument('--adapter', required=True)
    p.add_argument('--gpu', default='0'); p.add_argument('--mode', choices=['eager','graph'], required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:False'
    base = args.project/'benchmarks/five_suite_20261128'
    for key,name in {'TMPDIR':'tmp','HF_HOME':'hf_cache','XDG_CACHE_HOME':'vllm_cache',
                     'VLLM_CACHE_ROOT':'vllm_cache','TRITON_CACHE_DIR':'vllm_triton_cache',
                     'TORCHINDUCTOR_CACHE_DIR':'vllm_inductor_cache','CUDA_CACHE_PATH':'cuda_cache',
                     'FLASHINFER_WORKSPACE_BASE':'flashinfer_workspace','NUMBA_CACHE_DIR':'numba_cache'}.items():
        path=base/'runtime'/name; path.mkdir(exist_ok=True); os.environ[key]=str(path)
    os.environ['VLLM_RPC_BASE_PATH']=str(args.project/'.ipc')
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'result.json').exists(): raise ValueError('Existing speed canary result; do not overwrite')
    from PIL import Image
    from transformers import AutoProcessor
    from pixel.oneshot_io import prompt_text
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import vllm
    rows=[]
    with (base/'sft_curve_data_v2/train.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row.get('image') and 'system' in row and 'instruction' in row:
                rows.append(row)
            if len(rows)==4:break
    if len(rows)!=4: raise ValueError('Four training-only image prompts required')
    processor=AutoProcessor.from_pretrained(args.adapter)
    processor.image_processor.size={'shortest_edge':262144,'longest_edge':262144}
    prompts=[]
    for row in rows:
        with Image.open(row['image']) as image: source=image.convert('RGB')
        prompts.append({'prompt':prompt_text(processor,row),'multi_modal_data':{'image':source}})
    config = None if args.mode=='eager' else {'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes':[1,2,4],'max_cudagraph_capture_size':4}
    print(json.dumps({'phase':'initializing','scope':'training_only_speed_canary',
        'mode':args.mode,'compilation_config':config,'model_calls_used_for_benchmark_scores':0}),flush=True)
    engine=LLM(model=args.model,tokenizer=args.adapter,dtype='bfloat16',max_model_len=16384,
        max_num_seqs=4,max_num_batched_tokens=4096,gpu_memory_utilization=.90,
        enforce_eager=args.mode=='eager',enable_sleep_mode=False,enable_lora=True,max_lora_rank=16,
        max_loras=1,limit_mm_per_prompt={'image':1,'video':0},
        mm_processor_kwargs={'size':{'shortest_edge':262144,'longest_edge':262144}},
        generation_config='vllm',seed=42,compilation_config=config,
        kernel_config={'enable_jit_warmup':False})
    request=LoRARequest('retained-epoch1-speed',1,args.adapter)
    warm=SamplingParams(temperature=0,max_tokens=16,min_tokens=16,ignore_eos=True,seed=42)
    engine.generate(prompts,warm,lora_request=request,use_tqdm=False)
    sample=SamplingParams(temperature=0,max_tokens=256,min_tokens=256,ignore_eos=True,seed=42)
    started=time.monotonic(); responses=engine.generate(prompts,sample,lora_request=request,use_tqdm=False)
    elapsed=time.monotonic()-started
    counts=[len(r.outputs[0].token_ids) for r in responses]
    if counts!=[256]*4: raise ValueError('Canary token denominator differs')
    result={'scope':'training_only_speed_canary_not_validation','mode':args.mode,
        'vllm':vllm.__version__,'training_row_ids':[r['id'] for r in rows],
        'tokens':sum(counts),'tokens_per_response':counts,'elapsed_seconds':elapsed,
        'aggregate_tokens_per_second':sum(counts)/elapsed,'batch_size':4,
        'compilation_config':config,'benchmark_answers_repeated':0,
        'effective_cudagraph_mode':engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name,
        'effective_compile_mode':int(engine.llm_engine.vllm_config.compilation_config.mode),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    engine.llm_engine.engine_core.shutdown(timeout=30)


if __name__=='__main__':main()
