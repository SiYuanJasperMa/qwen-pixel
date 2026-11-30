"""Pin and prepare full PIE-Bench++; preserve its captions/actions without a teacher rewrite."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import requests
import pyarrow.parquet as pq
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
REPO = 'UB-CVML-Group/PIE_Bench_pp'
REVISION = '734a53b065f9e7140489558c5d0633b241c58b24'
RAW = BASE/'raw_benchmarks/pie_bench_pp'
OUT = BASE/'inputs/pie_bench_pp_test'
sys.path.insert(0, str(BASE.parents[1]))
from pixel.data_language import english_task

ADAPTER = 'piepp_native_annotation_instruction_v1'


def atomic(path, content):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(content)
    os.replace(temporary, path)


def instruction(row):
    # '+'/'-' are word-edit operations, not necessarily object addition/removal.
    # Retain native annotations verbatim to avoid inventing their interpretation.
    return ('Apply all annotated edits to this source image in one edited result.\n'
            'Source description (dataset): '+row['source_prompt']+'\n'
            'Desired description (dataset): '+row['target_prompt']+'\n'
            'Edit actions (original dataset JSON): '+row['edit_action']+'\n'
            'Object/attribute associations (original dataset JSON): '+row['aspect_mapping']+'\n'
            'Bracket markers highlight edited terms. Action positions refer to words in the source description. '
            'Apply every requested change together and preserve content outside the requested edits.')


def main():
    RAW.mkdir(exist_ok=True); (OUT/'images').mkdir(parents=True, exist_ok=True)
    session = requests.Session(); session.trust_env=False
    response = session.get('https://hf-mirror.com/api/datasets/'+REPO+'/revision/'+REVISION,
                           params={'blobs':'true'}, timeout=30)
    response.raise_for_status(); metadata=response.json()
    if metadata['sha'] != REVISION:
        raise ValueError('PIE-Bench++ revision mismatch')
    items=[]
    for item in metadata['siblings']:
        if not item['rfilename'].endswith('.parquet'):
            continue
        lfs=item['lfs']; items.append({'file':item['rfilename'],'bytes':lfs['size'],'sha256':lfs['sha256']})
    if len(items)!=10:
        raise ValueError('Expected ten PIE-Bench++ configuration files')
    atomic(RAW/'manifest.json',json.dumps({'repo':REPO,'revision':REVISION,'files':items},indent=2)+'\n')
    def download(item):
        path=RAW/item['file']; path.parent.mkdir(parents=True,exist_ok=True)
        cached=BASE/'raw_benchmarks/pie_original_images/random140.parquet'
        if item['file'].startswith('0_random_140/') and not path.exists() and cached.exists():
            if hashlib.sha256(cached.read_bytes()).hexdigest()==item['sha256']:
                try:
                    os.link(cached,path)
                except OSError:
                    shutil.copyfile(cached,path)
        if path.exists() and path.stat().st_size==item['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']:
            return path
        last=None
        for attempt in range(3):
            try:
                client=requests.Session();client.trust_env=False
                url='https://hf-mirror.com/datasets/'+REPO+'/resolve/'+REVISION+'/'+item['file']
                with client.get(url,stream=True,timeout=(20,60)) as r:
                    r.raise_for_status(); part=path.with_suffix('.part')
                    with part.open('wb') as stream:
                        for block in r.iter_content(1024**2):
                            if block:stream.write(block)
                        stream.flush();os.fsync(stream.fileno())
                if part.stat().st_size!=item['bytes'] or hashlib.sha256(part.read_bytes()).hexdigest()!=item['sha256']:
                    raise ValueError('PIE-Bench++ official file checksum mismatch')
                os.replace(part,path)
                print(json.dumps({'verified_file':item['file'],'bytes':item['bytes']}),flush=True)
                return path
            except Exception as exc:
                last=exc
                if isinstance(exc,OSError) and exc.errno in (28,122):raise
                time.sleep(2*(attempt+1))
        raise last
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(download,items))
    tasks=[]; annotations=[]; categories={}; ids=set(); edit_counts=[]
    for path in paths:
        category=path.parent.name; rows=pq.read_table(path).to_pylist();categories[category]=len(rows)
        for row in rows:
            identity=row['id']
            if identity in ids or not re.fullmatch(r'[A-Za-z0-9_-]+',identity):
                raise ValueError('Duplicate or unsafe PIE-Bench++ case identity')
            ids.add(identity)
            actions=json.loads(row['edit_action']); aspects=json.loads(row['aspect_mapping'])
            if not isinstance(actions,dict) or not isinstance(aspects,dict):
                raise ValueError('Unexpected native PIE-Bench++ annotation schema')
            prompt=instruction(row)
            if not english_task({'instruction':prompt}):
                raise ValueError('Non-English PIE-Bench++ condition')
            source=OUT/'images'/('piepp_'+identity+'.png')
            raw=row['image']['bytes']
            if not source.exists():
                with Image.open(io.BytesIO(raw)) as im:
                    rgb=ImageOps.exif_transpose(im).convert('RGB')
                    rgb.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                    temp=source.with_suffix('.tmp');rgb.save(temp,format='PNG',compress_level=1)
                    os.replace(temp,source)
            with Image.open(source) as im:
                im.load(); size=list(im.size)
                pixel_hash=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            task={'id':'piepp_'+identity,'benchmark':'PIE-Bench++','split':'evaluation','image':str(source),
                  'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'source_group':'pie_shared_source/'+identity,'instruction':prompt,'edit_type':category,
                  'official_repo':REPO,'official_revision':REVISION,'instruction_adapter':ADAPTER,
                  'native_edit_count':len(actions),'evaluation_mask_visible_to_model':False}
            tasks.append(task);edit_counts.append(len(actions))
            annotations.append({'case_id':task['id'],'original_shared_image_id':identity,'source_prompt':row['source_prompt'],
                                'target_prompt':row['target_prompt'],'edit_action':actions,'aspect_mapping':aspects,
                                'blended_words':row['blended_words'],'mask_rle':row['mask'],'source_size':size,
                                'source_rgb_sha256':pixel_hash,'image_raw_sha256':hashlib.sha256(raw).hexdigest()})
    if len(tasks)!=700:
        raise ValueError(f'Expected full 700-case PIE-Bench++, found {len(tasks)}')
    tasks.sort(key=lambda t:t['id'])
    text=''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in tasks)
    atomic(OUT/'tasks.jsonl',text)
    atomic(OUT/'evaluation_annotations.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in annotations))
    atomic(OUT/'training_protection.json',json.dumps({'dataset':'PIE-Bench++','shared_original_PIE_images':True,
        'SFT_RL_usage':'forbidden','source_ids':[r['original_shared_image_id'] for r in annotations],
        'source_rgb_hashes':[r['source_rgb_sha256'] for r in annotations]},indent=2)+'\n')
    manifest={'suite':'PIE-Bench++','namespace':'pie_bench_pp','repo':REPO,'revision':REVISION,
              'prepared_cases':700,'scheduled_full_cases':700,'verified_shards':10,'expected_shards':10,
              'assets_complete':True,'source_groups':700,'categories':categories,'updated':time.time(),
              'instruction_adapter':ADAPTER,'input':'one source RGB + native source/target descriptions and edit/attribute annotations in a fixed textual template',
              'mask_usage':'evaluation only; excluded from generation inputs','target_image_visible_to_model':False,
              'native_metrics_status':'pending; interim adapted outcome judge over all requested edits',
              'multi_edit_cases':sum(n>1 for n in edit_counts),'mean_native_edit_count':sum(edit_counts)/700,
              'task_sha256':hashlib.sha256(text.encode()).hexdigest(),'replaces':'original PIE-Bench by explicit user selection'}
    atomic(OUT/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    # Existing live queues use this slot name; all task IDs and physical outputs
    # are distinct and explicitly versioned as PIE-Bench++.
    aliases=[(BASE/'inputs/pie_bench_test',OUT),
             *[(BASE/'runs'/name/'pie_bench',BASE/'runs'/name/'pie_bench_pp')
               for name in ['official_teacher_benchmarks','official_qwen_benchmarks','official_qwen_scores']]]
    for alias,target in aliases:
        if alias.exists() or alias.is_symlink():
            if alias.resolve()!=target.resolve():raise ValueError('Original PIE slot already contains another dataset')
            continue
        target.mkdir(parents=True,exist_ok=True);alias.symlink_to(target,target_is_directory=True)
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
