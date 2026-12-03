"""Frozen two-image critic with immutable completed-reply caching for full RL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE=Path(__file__).resolve().parents[1]
for path in [CODE,CODE/'scripts',CODE/'rl',CODE/'benchmarks/five_suite_20261128']:sys.path.insert(0,str(path))
from full_grpo_queue import write
from full_grpo_runtime import configure


def main():
    p=argparse.ArgumentParser()
    for name in ['project','directory','runtime','auth-file']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=1);a=p.parse_args()
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.resolve())
    if a.auth_file.stat().st_mode & 0o077:raise ValueError('Auth file must remain owner-only')
    configure(a.runtime);os.environ['QWEN_PIXEL_API_AUTH_PATH']=str(a.auth_file)
    from pixel.outcome_critic import identity,PROTOCOL
    import pixel.paper_judge_v3 as grader
    import api_probe
    grader.BASE=a.runtime  # temporary images are data, not changes to frozen grader code
    original_call=api_probe.native_call
    def cached_call(model,source,instruction,reference=None,**kwargs):
        key=hashlib.sha256(json.dumps({'model':model,'source':hashlib.sha256(source.read_bytes()).hexdigest(),
            'instruction':instruction,'options':{k:v for k,v in kwargs.items() if k!='extra_images'},
            'extra_images':[(label,hashlib.sha256(Path(path).read_bytes()).hexdigest()) for label,path in kwargs.get('extra_images',[])]},
            sort_keys=True).encode()).hexdigest()
        path=a.directory/'completed_raw_replies'/(key+'.json')
        failure=a.directory/'raw_call_failures'/(key+'.json')
        if path.exists():
            value=json.loads(path.read_text());return value['raw_reply'],value['metadata']
        if failure.exists():raise RuntimeError('Previous raw judge outcome unknown; no repeated call')
        try:
            from pixel.execution_capacity import execution_slot
            with execution_slot(a.project/'benchmarks/five_suite_20261128/runs/judge_api_gate_v1',1):
                raw,metadata=original_call(model,source,instruction,reference,**kwargs)
        except Exception as exc:
            write(failure,{'status':'pending','error':type(exc).__name__+': '+str(exc)[:400],'time':time.time()})
            raise
        write(path,{'raw_reply':raw,'metadata':metadata,'completed_at':time.time()})
        return raw,metadata
    api_probe.native_call=cached_call
    write(a.directory/'model_ready.json',{'protocol':PROTOCOL,'workers':a.workers,'scope':'training_only_critic',
        'grader_sha256':hashlib.sha256(Path(grader.__file__).read_bytes()).hexdigest(),'ready_at':time.time()})
    seen=set()
    def one(path):
        request=json.loads(path.read_text());key=request['key']
        source=Path(request['source']);edited=Path(request['edited'])
        if (not source.resolve().is_relative_to(a.project) or not edited.resolve().is_relative_to(a.project)
                or request.get('protocol')!=PROTOCOL or identity(source,edited,request['instruction'])!=key):
            raise ValueError('Critic source, output or protocol identity differs')
        result=grader.judge(source,edited,request['instruction'],model='GPT-5.6-Sol')
        result.update(key=key,finished_at=time.time());write(a.directory/'responses'/(key+'.json'),result)
    while True:
        paths=[p for p in sorted((a.directory/'requests').glob('*.json')) if p.stem not in seen
               and not (a.directory/'responses'/p.name).exists() and not (a.directory/'failures'/p.name).exists()]
        if paths:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                jobs=[(path,pool.submit(one,path)) for path in paths]
                for path,future in jobs:
                    try:future.result()
                    except Exception as exc:write(a.directory/'failures'/path.name,
                        {'status':'judge_pending','error':type(exc).__name__+': '+str(exc)[:500],'time':time.time()})
                    seen.add(path.stem)
        time.sleep(1)


if __name__=='__main__':main()
