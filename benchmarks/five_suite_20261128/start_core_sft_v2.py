"""Start the declared two-pass SFT once audited data is actually frozen."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--code-commit',required=True)
    p.add_argument('--gpu',type=int,default=4);p.add_argument('--eval-gpu',type=int,default=5)
    p.add_argument('--output-run',default='core_sft_full_v3');args=p.parse_args()
    repo=Path(__file__).resolve().parents[2];base=args.project/'benchmarks/five_suite_20261128'
    output=base/'runs'/args.output_run;receipt=output/'launch.json'
    if receipt.exists():raise ValueError('Existing training launch receipt; inspect before restarting')
    actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if actual!=args.code_commit:raise ValueError('Immutable code checkout differs from launch commit')
    save(receipt,{'phase':'waiting_for_frozen_data','code_commit':actual,'gpu':args.gpu,'eval_gpu':args.eval_gpu,'started':time.time()})
    deadline=time.time()+172800;manifest=base/'sft_curve_data_v2/manifest.json'
    while not manifest.exists():
        if time.time()>deadline:raise TimeoutError('Audited data did not freeze within two days')
        time.sleep(30)
    data=json.loads(manifest.read_text())
    if not data.get('final_frozen')or not data.get('all_tests_protected'):raise ValueError('Data is not cleared for the declared training run')
    path=manifest.parent/'train.jsonl'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=data['train_sha256']:raise ValueError('Frozen training data changed')
    rows=data['training_rows'];steps=rows
    checkpoints=sorted({math.ceil(rows/8),math.ceil(rows/4),math.ceil(rows/2),rows})
    while True:
        used=int(subprocess.check_output(['nvidia-smi',f'--id={args.gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if used<1024:break
        if time.time()>deadline:raise TimeoutError('Training GPU is in use by another workload')
        time.sleep(30)
    model=args.project.parent/'robojudge_v4q/models/Qwen3.8-27B'
    command=[sys.executable,'-u',str(repo/'train/run_pixel_sft_runtime.py'),'train','--model',str(model),
             '--data',str(path),'--output',str(output/'train'),'--steps',str(steps),'--accum','2',
             '--rank','16','--lr','2e-5','--warmup',str(max(5,math.ceil(.03*steps))),
             '--save-every',str(steps+1),'--save-at-steps',','.join(map(str,checkpoints)),
             '--keep-checkpoint-training-state','--checkpoint-hook',str(repo/'scripts/eval_core_checkpoint_v2.py'),
             '--gradient-checkpointing','--max-seq-len','8192','--image-max-pixels','262144',
             '--nonzero-weight','1','--geometry-weight','1','--lora-scope','hybrid','--eval-every','0',
             '--supervised-token-budget','0','--seed','42']
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(args.gpu);env['LOCAL_RANK']='0'
    env['QWEN_PIXEL_PROJECT']=str(args.project);env['QWEN_PIXEL_RUNTIME_ROOT']=str(base);env['QWEN_PIXEL_CODE_COMMIT']=actual
    env['QWEN_PIXEL_CHECKPOINT_GPU']=str(args.eval_gpu);env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONPATH']=str(base/'runtime/site')+':'+str(repo)+':'+str(repo/'train')
    for key,folder in [('TMPDIR','tmp'),('HF_HOME','hf_cache'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','torch_cache')]:
        directory=base/'runtime'/folder;directory.mkdir(parents=True,exist_ok=True);env[key]=str(directory)
    state={'phase':'launching','code_commit':actual,'data_sha256':data['train_sha256'],'training_rows':rows,
           'planned_epochs':2,'steps':steps,'checkpoint_steps':checkpoints,'gpu':args.gpu,'eval_gpu':args.eval_gpu,'command':command}
    save(receipt,state);print(json.dumps(state),flush=True)
    child=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL)
    state.update(phase='training_process_started',child_pid=child.pid);save(receipt,state)
    code=child.wait();state.update(phase='complete'if code==0 else'failed',exit_code=code,finished=time.time());save(receipt,state)
    if code:raise RuntimeError('SFT process failed; inspect preserved checkpoint and log')


if __name__=='__main__':main()
