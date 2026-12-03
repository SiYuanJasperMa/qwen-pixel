"""Stop an owned scorer only when all threads are frozen and API cache locks are absent."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def owned(argv,command):
    if command[:1]==['env']:
        position=1
        while position<len(command) and '=' in command[position]:position+=1
        command=command[position:]
    return argv==command


def active_cache_locks(proc,pid,cache):
    names=[];prefix=str(Path(cache).resolve())+'/'
    for fd in (Path(proc)/str(pid)/'fd').iterdir():
        try:target=os.readlink(fd).removesuffix(' (deleted)')
        except FileNotFoundError:continue
        if target.startswith(prefix) and target.endswith('.lock'):names.append(target)
    return names


def thread_states(pid):
    states=[]
    for path in (Path('/proc')/str(pid)/'task').iterdir():
        text=(path/'status').read_text()
        states.append(next(l.split()[1] for l in text.splitlines() if l.startswith('State:')))
    return states


def main():
    p=argparse.ArgumentParser();p.add_argument('--lifecycle',type=Path,required=True)
    p.add_argument('--expected-pid',type=int,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    if a.receipt.exists():raise ValueError('Stop attempt already has a receipt; inspect before another action')
    life=json.loads(a.lifecycle.read_text());pid=life['child_pid']
    argv=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    if life['status']!='running' or pid!=a.expected_pid or not owned(argv,life['command']):
        raise ValueError('Scorer identity changed; no signal sent')
    os.kill(pid,signal.SIGSTOP)
    try:
        deadline=time.monotonic()+2
        states=thread_states(pid)
        while time.monotonic()<deadline and any(s not in ('T','t') for s in states):
            time.sleep(.02);states=thread_states(pid)
        locks=active_cache_locks('/proc',pid,a.cache)
    except Exception:
        os.kill(pid,signal.SIGCONT)
        raise
    if not states or any(s not in ('T','t') for s in states) or locks:
        os.kill(pid,signal.SIGCONT)
        result={'status':'kept_running','resume_signal_requested':True,
                'reason':'inflight_or_pause_unverified','active_cache_locks':len(locks),'pid':pid}
    else:
        os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline and (Path('/proc')/str(pid)).exists():time.sleep(.05)
        final=json.loads(a.lifecycle.read_text())
        gone=not (Path('/proc')/str(pid)).exists()
        result={'status':'stopped_at_quiescent_boundary' if gone and final.get('exit_code') is not None else 'stop_pending',
            'pid':pid,'verified_all_threads_paused':True,'inflight_cache_locks':0,
            'process_exited':gone,'raw_lifecycle_status':final['status'],'raw_exit_code':final.get('exit_code')}
    a.receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
