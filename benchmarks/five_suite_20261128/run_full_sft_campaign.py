"""Run the authorized LoRA-vLLM comparison, then the independent full SFT.

Commands live in a reviewable manifest. No repeated completions, training
retries, LoRA continuation or RL. Each phase records its actual exit status.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE/'benchmarks/five_suite_20261128'))


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    manifest=read(a.manifest);project=Path(manifest['project']);base=project/'benchmarks/five_suite_20261128'
    state=Path(manifest['campaign_state'])
    lock=(base/'runtime/full_sft27_campaign.lock').open('a')
    if manifest.get('wait_existing_generation'):
        print(json.dumps({'waiting_existing_campaign_lock':True,'pid':os.getpid()}),flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
    else:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
              'controller_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pid':os.getpid()}
    if state.exists():raise ValueError('Existing campaign: inspect before any relaunch')
    def policy():
        value=read(project/'TRAINING_POLICY.json')
        if (value.get('full_sft_27b_authorized') is not True or value.get('full_sft_planned_epochs')!=1
                or value.get('allow_lora_continuation') is not False or value.get('allow_rl') is not False):
            raise RuntimeError('Campaign authorization changed')
    def phase(name,command):
        policy();write(state,{**identity,'stage':name,'command':command,'started_at':time.time()})
        lifecycle = Path(manifest['train_lifecycle']) if name=='full_parameter_sft27' else Path(manifest['eval_output'])/'generation_lifecycle.json'
        receipt = {'command':command,'status':'starting','started_at':time.time(),'supervisor_pid':os.getpid()}
        write(lifecycle,receipt)
        with state.with_name(name+'.log').open('ab') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            receipt.update(status='running',child_pid=child.pid);write(lifecycle,receipt)
            write(state,{**identity,'stage':name,'command':command,'child_pid':child.pid,'started_at':time.time()})
            code=child.wait()
        receipt.update(status='complete' if code==0 else 'failed',exit_code=code,ended_at=time.time())
        write(lifecycle,receipt)
        write(state.with_name(name+'_exit.json'),{'exit_code':code,'ended_at':time.time(),'command':command})
        if code:raise RuntimeError(name+' failed with exit code '+str(code)+'; no automatic retry')
    try:
        output=Path(manifest['eval_output'])
        if manifest.get('wait_existing_generation'):
            deadline=time.time()+86400
            while not (output/'generation_exit.json').exists():
                policy()
                existing=read(output/'generation_lifecycle.json')
                if existing.get('status')=='failed':
                    raise RuntimeError('Existing generation failed; preserve outputs and diagnose before recovery')
                write(state,{**identity,'stage':'waiting_existing_vllm_generation',
                    'generation':read(output/'generation_summary.json'),'updated':time.time()})
                if time.time()>deadline:raise TimeoutError('Existing generation has no successful terminal receipt')
                time.sleep(30)
        saved_generation=read(output/'generation_exit.json')
        saved_summary=read(output/'generation_summary.json')
        if manifest.get('reuse_completed_generation'):
            if (saved_generation.get('exit_code')!=0 or not saved_summary.get('complete')
                    or saved_summary.get('recorded')!=200):
                raise ValueError('Recovery requires a proven complete generation; never repeat model calls')
            saved_identity=read(output/'eval_run.json')
            current_tasks=base/'inputs/editval200_v1/tasks.jsonl'
            if saved_identity.get('tasks_sha256')!=hashlib.sha256(current_tasks.read_bytes()).hexdigest():
                raise ValueError('Completed generation task identity changed')
            write(state,{**identity,'stage':'reusing_completed_generation','outputs_repeated':0,'updated':time.time()})
        else:
            phase('lora_epoch1_vllm_generation',manifest['eval_command'])
        generation=read(output/'generation_summary.json')
        if not generation.get('complete') or generation.get('recorded')!=200:
            raise RuntimeError('vLLM generation denominator incomplete')
        from reconcile_editval_scores import classify
        tasks=[json.loads(line) for line in (base/'inputs/editval200_v1/tasks.jsonl').read_text().splitlines()]
        deadline=time.time()+86400
        while True:
            policy();verdicts=[]
            for task in tasks:
                folder=output/'cases'/task['id'];generated=read(folder/'result.json')
                score=read(base/'runs/paper_checkpoint_scores_v3/editval'/output.name/(task['id']+'.json'))
                verdicts.append({'id':task['id'],**classify(task,generated,score,folder)})
            terminal={'judged','method_failure','execution_budget_failure'}
            complete=sum(v['status'] in terminal for v in verdicts)
            summary={'name':output.name,'scheduled':200,'completed':complete,
                'judged':sum(v['status']=='judged' for v in verdicts),
                'image_pass':sum(v.get('image_pass') is True for v in verdicts),
                'pending':200-complete,'backend':'vllm','updated':time.time(),
                'overall_pass_rate':sum(v.get('image_pass') is True for v in verdicts)/200 if complete==200 else None,
                'final_comparison_ready':complete==200}
            write(output/'summary.json',summary)
            write(state,{**identity,'stage':'waiting_lora_epoch1_quality','comparison':summary,'updated':time.time()})
            if complete==200:break
            if time.time()>deadline:raise TimeoutError('LoRA-vLLM quality denominator remains open; no training started')
            time.sleep(30)
        write(state.with_name('lora_vllm_comparison_complete.json'),summary)
        free_deadline=time.time()+21600
        while True:
            used=[int(v) for v in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                '--format=csv,noheader,nounits'],text=True).splitlines()]
            if len(used)==8 and all(v<1024 for v in used):break
            write(state,{**identity,'stage':'waiting_eight_training_gpus','memory_used_mib':used,'updated':time.time()})
            if time.time()>free_deadline:raise TimeoutError('Eight training GPUs did not become available')
            policy();time.sleep(30)
        # This process runs in the same eight-GPU worker. Generation has exited
        # before full SFT starts, leaving all eight GPUs available to training.
        phase('full_parameter_sft27',manifest['train_command'])
        final=read(Path(manifest['train_output'])/'summary.json')
        if not final.get('completed') or final.get('dataset_passes')!=1 or not final.get('includes_vision'):
            raise RuntimeError('Full SFT process exited without the complete one-epoch result')
        write(state,{**identity,'stage':'training_complete','summary':final,'ended_at':time.time()})
    except Exception as exc:
        previous=read(state)
        write(state,{**previous,'stage':'failed','failed_stage':previous.get('stage'),
            'error_type':type(exc).__name__,'error':str(exc),'ended_at':time.time()})
        raise


if __name__=='__main__':main()
