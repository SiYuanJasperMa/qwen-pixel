"""Grade GPU-written immutable image pairs with existing host authentication."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1];sys.path.insert(0,str(ROOT))
from pixel.paper_judge_v3 import judge
from pixel.outcome_critic import identity,PROTOCOL


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    (args.directory/'responses').mkdir(parents=True,exist_ok=True)
    print(json.dumps({'critic_ready':True,'protocol':PROTOCOL,'workers':args.workers}),flush=True)
    def one(path):
        request=json.loads(path.read_text());key=request['key']
        source,edited=Path(request['source']),Path(request['edited'])
        if not source.resolve().is_relative_to(ROOT.resolve())or not edited.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Critic image paths outside the authorized project')
        if identity(source,edited,request['instruction'])!=key:raise ValueError('Critic input changed after enqueue')
        result=judge(source,edited,request['instruction'],model='GPT-5.6-Sol')
        result.update(key=key,finished=time.time())
        dest=args.directory/'responses'/(key+'.json');temp=dest.with_suffix('.tmp')
        temp.write_text(json.dumps(result,ensure_ascii=False,indent=2));os.replace(temp,dest)
        print(json.dumps({'critic_key':key,'image_pass':result['image_pass']}),flush=True)
    failures={}
    while True:
        pending=[]
        for path in (args.directory/'requests').glob('*.json'):
            key=path.stem
            if (args.directory/'responses'/(key+'.json')).exists():continue
            failed=failures.get(key,{})
            if failed.get('attempts',0)>=3 or time.time()-failed.get('time',0)<60:continue
            pending.append(path)
        if pending:
            with ThreadPoolExecutor(max_workers=args.workers)as pool:
                jobs={pool.submit(one,path):path.stem for path in pending}
                for future in as_completed(jobs):
                    key=jobs[future]
                    try:future.result()
                    except Exception as exc:
                        failed={'attempts':failures.get(key,{}).get('attempts',0)+1,'time':time.time(),
                                'error_type':type(exc).__name__,'error':str(exc)[:500]}
                        failures[key]=failed
                        path=args.directory/'failures'/(key+'.json');path.parent.mkdir(exist_ok=True)
                        path.write_text(json.dumps(failed,indent=2))
                        print(json.dumps({'critic_pending':key,'error_type':type(exc).__name__}),flush=True)
        time.sleep(2)


if __name__=='__main__':main()
