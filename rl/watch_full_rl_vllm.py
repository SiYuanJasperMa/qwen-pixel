"""Evaluate complete full-RL checkpoints once with the frozen single-call protocol."""
import argparse
import hashlib
import json
import math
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
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def validate_checkpoint(folder,update,source_model):
    folder=Path(folder);marker=read(folder/'checkpoint_complete.json')
    identity=read(folder/'training_identity.json');index=read(folder/'model.safetensors.index.json')
    if not (marker.get('method')=='full_parameter_grpo' and marker.get('optimizer_updates')==update
            and marker.get('full_model') is True and marker.get('includes_vision') is True
            and identity.get('method')=='full_parameter_grpo' and identity.get('optimizer_updates')==update
            and identity.get('model')==source_model and identity.get('all_parameters_trainable') is True
            and identity.get('initialized_from_adapter') is False and identity.get('trainable_parameters')==27356728560
            and identity.get('export_dtype')=='bfloat16' and index.get('metadata',{}).get('total_size')==54713457120):
        raise ValueError('Full-RL checkpoint identity mismatch')
    files=set(index.get('weight_map',{}).values());hashes=identity.get('weight_files_sha256',{})
    if len(files)!=13 or set(hashes)!=files:raise ValueError('Incomplete full-RL weight inventory')
    for name in files:
        path=folder/name
        if path.parent.resolve()!=folder.resolve() or not path.is_file() or path.stat().st_size<=0 or len(hashes[name])!=64:
            raise ValueError('Invalid full-RL shard')
    gradient=read(folder.parent/'gradient_check.json')
    if not (gradient.get('nonzero_update') is True and gradient.get('includes_vision') is True
            and gradient.get('reference_unchanged') is True):raise ValueError('Full-RL update canary missing')
    return identity


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    m=read(a.manifest);project=Path(m['project']);base=project/'benchmarks/five_suite_20261128'
    if read(project/'TRAINING_POLICY.json').get('rl_eval_enabled') is False:
        raise ValueError('RL checkpoint evaluation is disabled by the current user instruction')
    training=Path(m['train_output']);state=Path(m['state']);completed={}
    if state.exists():raise ValueError('Existing watcher history must be inspected; no blind restart')
    deadline=time.monotonic()+7*86400
    while time.monotonic()<deadline:
        if read(project/'TRAINING_POLICY.json').get('rl_eval_enabled') is False:
            return
        if read(project/'TRAINING_POLICY.json').get('rl_requested') is not True:raise ValueError('RL authorization withdrawn')
        for update in (25,50,100):
            if str(update) in completed:continue
            checkpoint=training/f'checkpoint-update-{update}'
            if not (checkpoint/'checkpoint_complete.json').exists():continue
            identity=validate_checkpoint(checkpoint,update,m['source_model'])
            name=f"RL-Qwen3.8-27B-{m['run_name']}-u{update}-vllm032"
            out=base/'runs/editval200_v1'/name
            if (out/'eval_run.json').exists():raise ValueError('An evaluation exists; never replay completed calls')
            out.mkdir(parents=True,exist_ok=True)
            write(out/'checkpoint_source.json',{'checkpoint':str(checkpoint),'method':'full_parameter_grpo',
                'optimizer_updates':update,'full_model':True,'includes_vision':True,
                'sft_source_model':m['source_model'],'sft_training_data_sha256':m['sft_data_sha256'],
                'rl_tasks_sha256':identity['gate']['tasks_sha256'],'training_code_commit':identity['code_commit'],
                'training_identity_sha256':hashlib.sha256((checkpoint/'training_identity.json').read_bytes()).hexdigest()})
            free_deadline=time.monotonic()+21600
            while True:
                total,free=map(int,subprocess.check_output(['nvidia-smi','--id='+str(m['eval_gpu']),
                    '--query-gpu=memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(','))
                required=math.ceil(total*.92)+2048
                if free>=required:break
                write(state,{'stage':'waiting_eval_gpu','optimizer_updates':update,'free_mib':free,
                    'required_free_mib':required,'completed':completed,'updated_at':time.time()})
                if time.monotonic()>free_deadline:raise TimeoutError('No GPU free for the frozen evaluation budget')
                time.sleep(30)
            command=[*m['vllm_prefix'],m['eval_script'],'--project',str(project),'--model',str(checkpoint),
                '--name',name,'--out',str(out),'--gpu',str(m['eval_gpu']),'--batch-size','4','--decode-graphs']
            write(state,{'stage':'evaluating','optimizer_updates':update,'command':command,'completed':completed,'updated_at':time.time()})
            with (out/'generation.log').open('ab') as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                code=child.wait()
            write(out/'worker_exit.json',{'exit_code':code,'finished_at':time.time()})
            if code:raise RuntimeError('RL checkpoint generation failed; responses preserved and not replayed')
            generation=read(out/'generation_summary.json')
            if not (generation.get('complete') is True and generation.get('recorded')==200):
                raise ValueError('Successful worker did not close all200 generation cases')
            completed[str(update)]={'name':name,'generated':200,'quality_scoring':'separate serial worker'}
        if len(completed)==3:
            write(state,{'stage':'generation_complete','completed':completed,'updated_at':time.time()});return
        write(state,{'stage':'waiting_checkpoint','completed':completed,'updated_at':time.time()});time.sleep(30)
    raise TimeoutError('RL checkpoint watcher reached its seven-day boundary')


if __name__=='__main__':main()
