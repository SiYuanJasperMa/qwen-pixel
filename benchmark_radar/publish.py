"""Build and publish the current benchmark view, verifying public bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_radar.present import build, read, write


def html_payload(data, repo):
    """Remove only the exact HF serving additions; preserve all authored bytes."""
    data=re.sub(rb'<script>window\.huggingface=\{variables:\{"SPACE_CREATOR_USER_ID":"[0-9a-f]{24}"\}\};</script>',b'',data,count=1)
    data=re.sub(rb'<meta property="og:title" content="[^<>\"]*">',b'',data,count=1)
    thumbnail=('https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/'+repo+'.png').encode()
    for prefix in [b'<meta property="og:image" content="',b'<meta name="twitter:image" content="']:
        data=data.replace(prefix+thumbnail+b'">',b'',1)
    data=data.replace(b'<meta name="twitter:card" content="summary_large_image">',b'',1)
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--history-dir',type=Path)
    p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--repo',default='HuggingFriends/qwen-pixel-live')
    args=p.parse_args()
    plan=read(args.plan)
    cloud_runtime=Path(plan['root'])/'runtime/presentation'
    os.environ.setdefault('HF_HOME',str(cloud_runtime/'hf'))
    os.environ.setdefault('XDG_CACHE_HOME',str(cloud_runtime/'cache'))
    os.environ['HF_HUB_DISABLE_XET']='1'
    build(plan,args.output)
    if args.history_dir:
        history=args.output/'history/training'
        if not history.exists():
            shutil.copytree(args.history_dir,history)
    os.environ['HF_ENDPOINT']='https://hf-mirror.com'
    from huggingface_hub import HfApi
    api=HfApi(endpoint='https://hf-mirror.com',token=args.token_file.read_text().strip())
    info=api.upload_folder(repo_id=args.repo,repo_type='space',folder_path=str(args.output),
                          commit_message='Update fixed benchmark radar and task capability analysis',
                          allow_patterns=['index.html','progress.json','REPORT.md','benchmark_radar.*','radar-assets/*.jpg','history/training/*'])
    revision=info.oid
    base='https://'+args.repo.replace('/','-').lower()+'.static.hf.space'
    checks={}; errors={}
    for name in ['progress.json','index.html','benchmark_radar.svg']:
        expected=(args.output/name).read_bytes()
        for attempt in range(3):
            try:
                req=urllib.request.Request(base+'/'+name+'?revision='+revision+'&attempt='+str(attempt),
                                           headers={'Cache-Control':'no-cache'})
                with urllib.request.urlopen(req,timeout=30) as response:
                    actual=response.read()
                payload=html_payload(actual,args.repo) if name=='index.html' else actual
                if payload!=expected:
                    raise ValueError('Public content differs from the uploaded revision')
                if name=='progress.json':
                    parsed=json.loads(actual)
                    if parsed['tasks_sha256']!=plan['tasks_sha256']:
                        raise ValueError('Public cohort identity mismatch')
                checks[name]={'bytes':len(actual),'sha256':hashlib.sha256(actual).hexdigest(),
                              'payload_sha256':hashlib.sha256(payload).hexdigest(),
                              'exact_payload_match':True,'hosting_additions_removed':actual!=payload}
                break
            except Exception as exc:
                errors[name]=type(exc).__name__+': '+str(exc)[:200]
                if attempt<2:time.sleep(5)
        if name in checks:errors.pop(name,None)
    receipt={'at':time.time(),'repo':args.repo,'revision':revision,'url':base+'/index.html',
             'readback':checks,'errors':errors,'verified':len(checks)==3,'source_plan':str(args.plan),
             'tasks_sha256':plan['tasks_sha256'],
             'png_artifact':{'bytes':(args.output/'benchmark_radar.png').stat().st_size,
                             'sha256':hashlib.sha256((args.output/'benchmark_radar.png').read_bytes()).hexdigest(),
                             'public_download_verification':'not_required_for_inline_vector_page; external CDN separately unverified'}}
    write(Path(plan['root'])/'runtime/presentation/publication_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))
    if errors:raise SystemExit(2)


if __name__=='__main__':main()
