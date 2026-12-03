"""Evaluate each completed full-model checkpoint once in the vLLM environment."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def gpu_memory_budget(total_mib, free_mib):
    """Use the frozen evaluator's 92% device budget plus 2 GiB headroom."""
    if total_mib <= 0 or not 0 <= free_mib <= total_mib:
        raise ValueError('Invalid GPU memory snapshot')
    required = math.ceil(total_mib * .92) + 2048
    return {'total_mib': total_mib, 'free_mib': free_mib,
            'vllm_memory_fraction': .92, 'headroom_mib': 2048,
            'required_free_mib': required, 'ready': free_mib >= required}


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    m=read(a.manifest);root=Path(m['project']);base=root/'benchmarks/five_suite_20261128'
    training=Path(m['train_output']);state=Path(m['watch_state']);completed={}
    if state.exists():raise ValueError('Existing watcher receipt; inspect before relaunch')
    deadline=time.time()+7*86400
    while time.time()<deadline:
        policy=read(root/'TRAINING_POLICY.json')
        if policy.get('full_sft_27b_authorized') is not True:raise RuntimeError('Full SFT authorization withdrawn')
        for marker in sorted(training.glob('checkpoint-*/checkpoint_complete.json'),key=lambda p:int(p.parent.name.split('-')[-1])):
            source=read(marker);step=source['step']
            if str(step) in completed:continue
            if not source.get('full_model') or not source.get('includes_vision'):
                raise ValueError('Incomplete full-model checkpoint')
            name=f"SFT-Qwen3.8-27B-{m['run_name']}-e{source['dataset_passes']:.2f}-step{step}-vllm032"
            output=base/'runs/editval200_v1'/name
            if (output/'eval_run.json').exists():raise ValueError('Do not repeat an existing checkpoint evaluation')
            output.mkdir(parents=True,exist_ok=True)
            write(output/'checkpoint_source.json',{'checkpoint':str(marker.parent),'step':step,
                'dataset_passes':source['dataset_passes'],'training_rows':20120,
                'training_data_sha256':policy['comparison_data_sha256'],'method':'full_parameter_sft',
                'includes_vision':True,'code_commit':m['code_commit']})
            command=[*m['vllm_prefix'],m['eval_script'],'--project',str(root),'--model',str(marker.parent),
                     '--name',name,'--out',str(output),'--gpu',str(m['eval_gpu']),'--batch-size','4']
            if m.get('decode_graphs'):
                command.append('--decode-graphs')
            free_deadline=time.time()+21600
            while True:
                values=subprocess.check_output(['nvidia-smi','--id='+str(m['eval_gpu']),
                    '--query-gpu=memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
                if len(values)!=2:raise ValueError('Unparseable GPU memory snapshot')
                budget=gpu_memory_budget(*(int(v.strip()) for v in values))
                if budget['ready']:break
                write(state,{'stage':'waiting_eval_gpu','gpu':m['eval_gpu'],
                    'gpu_memory_budget':budget,'completed':completed,'updated':time.time()})
                if time.time()>free_deadline:raise TimeoutError('Insufficient free memory for the frozen vLLM budget')
                time.sleep(30)
            write(output/'gpu_memory_readiness.json',{'gpu':m['eval_gpu'],**budget,'checked_at':time.time()})
            write(state,{'stage':'evaluating_checkpoint','step':step,'command':command,'completed':completed,'updated':time.time()})
            with (output/'generation.log').open('ab') as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                code=child.wait()
            write(output/'worker_exit.json',{'exit_code':code,'finished':time.time()})
            if code:raise RuntimeError('Checkpoint generation failed; outputs preserved; no repeated calls')
            completed[str(step)]={'output_name':name,'generation_complete':True,'quality_scoring':'separate worker'}
        write(state,{'stage':'waiting_checkpoint','completed':completed,'updated':time.time()})
        final=read(training/'summary.json')
        if final.get('completed') and str(final.get('step')) in completed:
            write(state,{'stage':'generation_complete','completed':completed,'updated':time.time()});return
        time.sleep(30)
    raise TimeoutError('Checkpoint watcher reached its seven-day boundary')


if __name__=='__main__':main()
