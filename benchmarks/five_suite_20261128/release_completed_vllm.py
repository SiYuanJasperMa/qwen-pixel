"""Release only completed old-script engines after checking every saved case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.dont_write_bytecode=True


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def engine_children(parent):
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            stat=(p/'stat').read_text().split(') ',1)[1].split()
            command=(p/'cmdline').read_bytes().decode().split('\0')[0]
            if int(stat[1])==parent and command=='VLLM::EngineCore':result.append(int(p.name))
        except (OSError,ValueError):pass
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True);a=p.parse_args()
    if a.state.exists():raise ValueError('Existing cleanup receipt; inspect before relaunch')
    completed={};deadline=time.time()+6*3600
    while time.time()<deadline:
        for folder in sorted((a.output/'parallel_shards').glob('gpu*')):
            key=folder.name
            if key in completed:continue
            generated=folder/'generated';exit=read(generated/'generation_exit.json')
            summary=read(generated/'generation_summary.json')
            if exit.get('exit_code')!=0 or not summary.get('complete'):continue
            tasks_file=folder/'inputs/tasks.jsonl';manifest=read(tasks_file.parent/'manifest.json')
            if hashlib.sha256(tasks_file.read_bytes()).hexdigest()!=manifest['tasks_sha256']:
                raise ValueError('Shard input changed')
            tasks=[json.loads(l)for l in tasks_file.read_text().splitlines()]
            if summary.get('recorded')!=len(tasks) or exit.get('scheduled')!=len(tasks):
                raise ValueError('Completed shard denominator differs')
            for task in tasks:
                case=generated/'cases'/task['id'];actual=read(case/'result.json')
                if (actual.get('source_sha256')!=task['source_sha256'] or actual.get('instruction')!=task['instruction']
                        or not read(case/'call_metadata.json') or not (case/'visible_answer.txt').exists()):
                    raise ValueError('Case has incomplete response / execution evidence')
            pid=read(folder/'lifecycle.json')['pid'];proc=Path('/proc')/str(pid)
            if not proc.exists():
                completed[key]={'cases':len(tasks),'engine_stop_needed':False};continue
            command=(proc/'cmdline').read_bytes().decode().split('\0')
            if str(generated) not in command or not any('eval_editval_vllm.py' in part for part in command):
                # The original process may already be reaped or the PID reused.
                completed[key]={'cases':len(tasks),'engine_stop_needed':False,'original_process_not_present':True};continue
            engines=engine_children(pid)
            for engine in engines:
                try:os.kill(engine,signal.SIGTERM)
                except ProcessLookupError:pass
            completed[key]={'cases':len(tasks),'parent_pid':pid,'engine_stop_requested':engines,
                'inflight_model_calls':0,'answers_repeated':0,'requested_at':time.time()}
        write(a.state,{'stage':'releasing_completed_engines','shards':completed,'updated':time.time()})
        folders=list((a.output/'parallel_shards').glob('gpu*'))
        if folders and len(completed)==len(folders):
            verdicts={folder.name:read(folder/'exit.json') for folder in folders}
            if all(value.get('exit_code')==0 for value in verdicts.values()):
                write(a.state,{'stage':'complete','shards':completed,'worker_exits':verdicts,
                    'answers_repeated':0,'updated':time.time()});return
        time.sleep(5)
    raise TimeoutError('Completed-worker cleanup has not reached a proven terminal state')


if __name__=='__main__':main()
