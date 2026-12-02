"""Preserve a completed batch, then finish disjoint four-case batches on 8 GPUs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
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


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def descendants(pid):
    parents={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:parents[int(p.name)]=int((p/'stat').read_text().split(') ',1)[1].split()[1])
        except (OSError,ValueError):pass
    result=set();front={pid}
    while front:
        front={p for p,parent in parents.items() if parent in front and p not in result}
        result.update(front)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    m=read(a.manifest);root=Path(m['project']);base=root/'benchmarks/five_suite_20261128'
    original=read(m['original_campaign_manifest']);out=Path(original['eval_output']);state=Path(m['state'])
    frozen=base/'inputs/editval200_v1/tasks.jsonl';tasks=[json.loads(l) for l in frozen.read_text().splitlines()]
    if len(tasks)!=200 or len({t['id'] for t in tasks})!=200:raise ValueError('Expected unique frozen 200 cases')
    identity=read(out/'eval_run.json')
    if identity.get('tasks_sha256')!=sha(frozen) or identity.get('batch_size')!=4:
        raise ValueError('Original evaluation identity differs')
    if state.exists():raise ValueError('Existing handover receipt; inspect before retry')
    generation_lifecycle=out/'generation_lifecycle.json'
    lifecycle=read(generation_lifecycle);pid=lifecycle['child_pid']
    if lifecycle['command']!=original['eval_command']:raise ValueError('Generator command identity differs')
    write(state,{'stage':'waiting_completed_batch','generator_pid':pid,'updated':time.time()})
    deadline=time.time()+7200;group=0;retained=0
    if m.get('resume_handover_state'):
        saved=read(m['resume_handover_state']);retained=saved.get('retained',0)
        if saved.get('stage')!='safe_handover' or saved.get('inflight')!=0 or not 0<retained<200 or retained%4:
            raise ValueError('Recovery requires a verified closed batch handover')
        started=[t['id'] for t in tasks if (out/'cases'/t['id']/'call_started.json').exists()]
        if started!=[t['id'] for t in tasks[:retained]]:
            raise ValueError('Recovery would repeat or lose an already dispatched case')
        for t in tasks[:retained]:
            folder=out/'cases'/t['id'];result=read(folder/'result.json')
            if (not (folder/'visible_answer.txt').exists() or not read(folder/'call_metadata.json')
                    or result.get('source_sha256')!=t['source_sha256'] or result.get('instruction')!=t['instruction']):
                raise ValueError('Retained reply / execution outcome is incomplete')
        if read(generation_lifecycle).get('exit_code')!=-15:
            raise ValueError('Previous generator stop has no verified terminal receipt')
        write(state,{'stage':'verified_handover_recovery','retained':retained,'inflight':0,'updated':time.time()})
    while time.time()<deadline and not retained:
        if read(generation_lifecycle).get('status')!='running':
            raise RuntimeError('Generator exited before a safe handover; no automatic repeated calls')
        if group>=50:raise RuntimeError('Serial generation already complete; use its existing campaign')
        current=tasks[group*4:(group+1)*4]
        if not all((out/'cases'/t['id']/'result.json').exists() for t in current):
            time.sleep(.05);continue
        n=(group+1)*4
        if n==200:raise RuntimeError('Serial generation complete; handover unnecessary')
        if (out/'cases'/tasks[n]['id']/'call_started.json').exists():
            group+=1;continue
        command=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')
        if not any(str(out)==v for v in command) or not any('eval_editval_vllm.py' in v for v in command):
            raise ValueError('PID no longer belongs to the target evaluation')
        children=descendants(pid)
        os.kill(pid,signal.SIGSTOP)
        try:
            # Verify the stopped process before touching its completed answers.
            stop_deadline=time.time()+5
            while time.time()<stop_deadline:
                status=(Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[0]
                if status in ('T','t'):break
                time.sleep(.01)
            else:raise RuntimeError('Generator pause was not verified')
            started=[t['id'] for t in tasks if (out/'cases'/t['id']/'call_started.json').exists()]
            answered=[t['id'] for t in tasks if (out/'cases'/t['id']/'call_metadata.json').exists() and
                      (out/'cases'/t['id']/'visible_answer.txt').exists() and
                      (out/'cases'/t['id']/'result.json').exists()]
            if started!=answered or started!=[t['id'] for t in tasks[:n]]:
                os.kill(pid,signal.SIGCONT);group+=1;continue
            for t in tasks[:n]:
                result=read(out/'cases'/t['id']/'result.json')
                if result['source_sha256']!=t['source_sha256'] or result['instruction']!=t['instruction']:
                    raise ValueError('Retained completion input mismatch')
            retained=n
            write(state,{'stage':'safe_handover','retained':n,'inflight':0,'generator_pid':pid,
                         'completed_case_ids':started,'updated':time.time()})
            # All replies AND execution outcomes are persisted. Stop only this
            # generator's own process tree, preserving the platform GPU Job.
            for child in children:
                try:os.kill(child,signal.SIGTERM)
                except ProcessLookupError:pass
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
            break
        except BaseException:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
            raise
    if not retained:raise TimeoutError('No verified closed batch; original generation remains untouched')
    exit_deadline=time.time()+180
    while time.time()<exit_deadline:
        previous=read(generation_lifecycle)
        used=[int(v) for v in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'],text=True).splitlines()]
        if previous.get('exit_code') is not None and len(used)==8 and all(v<5500 for v in used):break
        time.sleep(2)
    else:raise RuntimeError('Old generator exit / eight free GPUs unverified; no shard launched')
    continuation=read(m['continuation_manifest'])
    write(base/'runs/current_full_sft27_training.json',{'run_name':continuation['run_name'],
        'commit_sha':continuation['code_commit'],'manifest':m['continuation_manifest'],
        'priority':'highest','planned_epochs':1,'model_initialization':'native pretrained base'})
    archive=out/'handover_history'
    archive.mkdir(exist_ok=True)
    for name in ['generation_lifecycle.json','generation_summary.json']:
        path=out/name
        if path.exists():(archive/name).write_bytes(path.read_bytes())
    groups=[tasks[i:i+4] for i in range(retained,200,4)]
    allocations=[[] for _ in range(8)]
    for i,g in enumerate(groups):allocations[i%8].extend(g)
    all_ids=[t['id'] for rows in allocations for t in rows]
    if len(all_ids)!=200-retained or len(set(all_ids))!=len(all_ids):raise ValueError('Shard coverage differs')
    workers=[]
    for gpu,rows in enumerate(allocations):
        if not rows:continue
        shard=out/'parallel_shards'/f'gpu{gpu}';input_path=shard/'inputs/tasks.jsonl'
        input_path.parent.mkdir(parents=True,exist_ok=True)
        input_path.write_text(''.join(json.dumps(t)+'\n' for t in rows))
        write(input_path.parent/'manifest.json',{'tasks_sha256':sha(input_path),'parent_tasks_sha256':sha(frozen)})
        generated=shard/'generated'
        for t in rows:
            destination=out/'cases'/t['id'];old=archive/'pre_call_cases'/t['id']
            if (destination/'call_started.json').exists():raise ValueError('Do not repeat an already dispatched case')
            old.parent.mkdir(parents=True,exist_ok=True);destination.rename(old)
            destination.symlink_to(generated/'cases'/t['id'],target_is_directory=True)
        command=[*m['vllm_prefix'],m['eval_script'],'--project',str(root),'--model',original['eval_command'][original['eval_command'].index('--model')+1],
                 '--adapter',identity['adapter'],'--name',identity['name'],'--out',str(generated),
                 '--tasks',str(input_path),'--gpu',str(gpu),'--batch-size','4']
        log=(shard/'worker.log').open('ab')
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        workers.append((gpu,rows,shard,child,log))
        write(shard/'lifecycle.json',{'status':'running','pid':child.pid,'command':command,'scheduled':len(rows),'started_at':time.time()})
    write(out/'parallel_generation_identity.json',{'retained_completions':retained,'shard_case_ids':[[t['id'] for t in rows]for rows in allocations],
        'outputs_per_case':1,'model_calls_repeated':0,'hardware':str(len(workers))+' x A800','batch_size':4,
        'parent_tasks_sha256':sha(frozen),'worker_script_sha256':sha(m['eval_script']),
        'original_script_sha256':identity['script_sha256'],'protocol':identity['protocol']})
    while any(child.poll() is None for _,_,_,child,_ in workers):
        recorded=sum((out/'cases'/t['id']/'result.json').exists() for t in tasks)
        write(state,{'stage':'parallel_vllm_generation','recorded':recorded,'scheduled':200,'retained':retained,'updated':time.time()})
        write(out/'generation_summary.json',{'name':identity['name'],'scheduled':200,'recorded':recorded,
            'complete':False,'backend':'vllm','parallel_gpus':len(workers),'updated':time.time()})
        time.sleep(10)
    failures=[]
    for gpu,rows,shard,child,log in workers:
        log.close();write(shard/'exit.json',{'exit_code':child.returncode,'finished_at':time.time()})
        if child.returncode:failures.append(gpu)
    if failures:raise RuntimeError('Shards failed; preserve replies and diagnose before any retry: '+str(failures))
    records=[read(out/'cases'/t['id']/'result.json') for t in tasks]
    for t,record in zip(tasks,records):
        if not record or record['source_sha256']!=t['source_sha256'] or record['instruction']!=t['instruction']:
            raise ValueError('Final generation coverage/input mismatch')
    write(out/'generation_summary.json',{'name':identity['name'],'scheduled':200,'recorded':200,'complete':True,
        'statuses':dict(Counter(r['status'] for r in records)),'backend':'vllm','parallel_gpus':len(workers),'updated':time.time()})
    write(out/'generation_exit.json',{'exit_code':0,'scheduled':200,'finished_at':time.time(),'parallel_handover':True})
    write(state,{'stage':'generation_complete','recorded':200,'retained':retained,'model_calls_repeated':0,'updated':time.time()})
    # A separate, explicit manifest controls quality closure and full training.
    code=subprocess.call(m['continuation_command'])
    if code:raise RuntimeError('Full-SFT continuation exited with code '+str(code))


if __name__=='__main__':main()
