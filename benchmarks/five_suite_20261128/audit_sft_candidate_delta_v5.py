"""Audit only frozen, previously unaudited candidate deltas; preserve active training."""
from __future__ import annotations
import argparse
import ast
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(os.environ.get('QWEN_PIXEL_PROJECT', '/mnt/bn/embodied-lf3/masiyuan/qwen_pixel'))
BASE = ROOT / 'benchmarks/five_suite_20261128'
CODE_ROOT = Path(__file__).resolve().parents[2]
OUT = None


def raw_digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def ordered_dedup(rows, indices):
    seen=set();kept=[];duplicates=[]
    for row in sorted(rows,key=lambda r:indices[r['id']]):
        identity=hashlib.sha256(json.dumps({k:row[k]for k in ['system','instruction','answer']},sort_keys=True).encode()+row['meta']['source_sha256'].encode()+row['meta']['mode'].encode()).hexdigest()
        if identity in seen:duplicates.append(row['id'])
        else:seen.add(identity);kept.append(row)
    return kept,duplicates


def cached_result(path,number,row):
    value=json.loads(path.read_text())
    if value['input_index']!=number or value['id']!=row['id'] or value['raw_sha256']!=raw_digest(row):
        raise ValueError('Completed audit cache does not match immutable input')
    return value['entry'],value['normalized']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)); os.replace(temp,path)


def image_keys(path):
    from PIL import Image
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        exact = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        gray = rgb.convert('L').resize((9,8),Image.Resampling.LANCZOS)
        pixels = list(gray.getdata()); value = 0
        for y in range(8):
            for x in range(8): value = (value<<1) | int(pixels[y*9+x]>pixels[y*9+x+1])
    return exact, value


def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8)
    p.add_argument('--execution-slot-dir',type=Path,required=True)
    p.add_argument('--model',default=str(ROOT.parent/'robojudge_v4q/models/Qwen3.8-27B'))
    p.add_argument('--input-manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    OUT=args.out.resolve()
    if OUT == (BASE/'sft_curve_data_v2').resolve():raise ValueError('Active frozen training output is protected')
    input_manifest=json.loads(args.input_manifest.read_text())
    if sha(input_manifest['input_path'])!=input_manifest['input_sha256']:raise ValueError('Frozen candidate input differs')
    if sha(input_manifest['prior_audit_path'])!=input_manifest['prior_audit_sha256']:raise ValueError('Prior conclusive audit differs')
    if sha(BASE/'sft_curve_data_v2/train.jsonl')!=input_manifest['current_train_sha256']:raise ValueError('Current frozen training differs')
    os.environ['QWEN_PIXEL_RUNTIME_ROOT']=str(BASE)
    from runtime_bootstrap import configure
    configure();args.execution_slot_dir.mkdir(parents=True,exist_ok=True)
    os.environ['QWEN_PIXEL_EXEC_SLOT_DIR']=str(args.execution_slot_dir.resolve())
    os.environ['QWEN_PIXEL_EXEC_SLOTS']=str(args.workers)
    sys.path.insert(0,str(CODE_ROOT));sys.path.insert(0,str(CODE_ROOT/'scripts'));sys.path.insert(0,str(CODE_ROOT/'train'))
    import torch
    torch.set_num_threads(1)
    from transformers import AutoProcessor
    from run_pixel_sft import encode
    from pixel.data_language import english_task,english_supervision
    from api_probe import audit,SYSTEM,PROMPT,run_code
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():raise ValueError('A frozen training manifest already exists')
    if (OUT/'audit.jsonl').exists()and not args.resume:raise ValueError('Previous audit exists; use explicit resume')
    legacy=[]
    raw=[json.loads(x)for x in Path(input_manifest['input_path']).read_text().splitlines()]
    if len(raw)!=input_manifest['rows'] or len({r['id']for r in raw})!=len(raw):raise ValueError('Delta count or identity differs')
    prior_ids={json.loads(x)['id']for x in Path(input_manifest['prior_audit_path']).read_text().splitlines()}
    if prior_ids & {r['id']for r in raw}:raise ValueError('Previously audited candidate must not be reprocessed')
    processor_local=threading.local()
    def get_processor():
        if not hasattr(processor_local,'value'):
            processor_local.value=AutoProcessor.from_pretrained(args.model)
            processor_local.value.image_processor.size={'shortest_edge':262144,'longest_edge':262144}
        return processor_local.value
    protected=[];groups=set();coverage={}
    for suite in ['magicbrush','emu_edit','gedit','pie_bench']:
        directory=BASE/'inputs'/(suite+'_test')
        manifest=json.loads((directory/'manifest.json').read_text())
        coverage[suite]=manifest.get('assets_complete',False)
        tasks=[json.loads(x)for x in (directory/'tasks.jsonl').read_text().splitlines()]
        protected.extend(Path(t['image'])for t in tasks)
        protected.extend(Path(t['reference_image'])for t in tasks if t.get('reference_image'))
        for task in tasks:
            if task.get('official_session'):groups.add('magicbrush/'+task['official_session'])
    for t in map(json.loads,(ROOT/'data/magicbrush_official_dev_v1/tasks.jsonl').read_text().splitlines()):
        path=Path(t['image']);protected.append(path if path.is_absolute()else ROOT/path)
        groups.add('magicbrush/'+t['id'].split('_')[2])
    for t in map(json.loads,(BASE/'inputs/editval200_v1/tasks.jsonl').read_text().splitlines()):protected.append(Path(t['image']))
    imgedit=BASE/'inputs/imgedit_singleturn'
    im=json.loads((imgedit/'manifest.json').read_text())
    coverage['imgedit']=sha(imgedit/'tasks.jsonl')==im['task_sha256'] and im['tasks']==737
    protected.extend(Path(t['image'])for t in map(json.loads,(imgedit/'tasks.jsonl').read_text().splitlines()))
    protected=sorted(set(protected))
    print(json.dumps({'phase':'building_protection','source_paths':len(protected),'input_rows':len(raw),'full_test_coverage':coverage}),flush=True)
    with ThreadPoolExecutor(max_workers=args.workers)as pool:keys=list(pool.map(image_keys,protected))
    # Protect every source in official Emu validation, including unselected rows.
    import io
    import pyarrow.parquet as pq
    for path in sorted((BASE/'raw_benchmarks/editval_validation/data').glob('*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8,columns=['image']):
            keys.extend(image_keys(io.BytesIO(r['image']['bytes']))for r in batch.to_pylist())
    exact_protected={a for a,b in keys};near_protected={b for a,b in keys}
    counts=collections.Counter();seen=set();start=time.time()
    audit_entries={};eligible={}
    def complete_lines(path):
        values=[]
        if not path.exists():return values
        text=path.read_text().splitlines()
        for i,line in enumerate(text):
            try:values.append(json.loads(line))
            except json.JSONDecodeError:
                if i!=len(text)-1:raise
        return values
    if args.resume:
        old_audit=complete_lines(OUT/'audit.jsonl');old_train=complete_lines(OUT/'eligible_unfrozen.jsonl')
        audit_entries={r['input_index']:r for r in old_audit}
        eligible={r['id']:r for r in old_train}
        for i,r in audit_entries.items():
            if raw[i]['id']!=r['id']:raise ValueError('Resumed input identity differs')
        # Preserve conclusive v2 execution failures; do not repeat failed code
        # merely to seek a successful label during this infrastructure change.
        audit_entries={i:r for i,r in audit_entries.items()if r['status']=='excluded'or r['id']in eligible}
        for filename,values in [('audit.jsonl',list(audit_entries.values())),('eligible_unfrozen.jsonl',list(eligible.values()))]:
            path=OUT/filename;shutil.copyfile(path,path.with_suffix('.before_v3_resume_'+str(time.time_ns())+'.jsonl'))
            path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in values))
        for r in audit_entries.values():
            counts[r['status']]+=1
            if r.get('reason'):counts['reason:'+r['reason']]+=1
        for r in eligible.values():
            seen.add(hashlib.sha256(json.dumps({k:r[k]for k in ['system','instruction','answer']},sort_keys=True).encode()+r['meta']['source_sha256'].encode()+r['meta']['mode'].encode()).hexdigest())
        print(json.dumps({'resumed_completed_rows':len(audit_entries),'eligible_rows_preserved':len(eligible),'workers':args.workers}),flush=True)
    source_cache={};source_lock=__import__('threading').Lock()
    (OUT/'images').mkdir(exist_ok=True);(OUT/'work').mkdir(exist_ok=True)
    spool=OUT/'completed_spool_v4';spool.mkdir(exist_ok=True)
    def one(pair):
        number,row=pair;meta=row.get('meta',{});entry={'id':row['id'],'input_index':number,'status':'excluded'}
        if number in audit_entries:return None,None
        cached=spool/f'{number:08d}.json'
        if cached.exists():return cached_result(cached,number,row)
        try:
            if not english_task(row)or not english_supervision(row):raise ValueError('non_English_supervision')
            code=json.loads(row['answer'])['executable_code'];audit(code)
            mode=meta.get('mode',meta.get('generation_mode'))
            if mode not in ('rft','ti'):raise ValueError('construction_mode_missing')
            instruction=meta.get('instruction')
            if number>=len(legacy):
                proof=input_manifest['records'][row['id']]
                record=Path(proof['path'])
                if sha(record)!=proof['sha256']:raise ValueError('Frozen quality provenance hash differs')
                q=json.loads(record.read_text())
                judge=q.get('judge',{})
                dimensions=['instruction_adherence','preservation','visual_quality','target_extent_score']
                if not all(type(judge.get(k)) in (int,float) and 4<=judge[k]<=5 for k in dimensions) or judge.get('pass') is not True or judge.get('target_extent_complete') is not True:raise ValueError('Strict image quality evidence missing')
                if q.get('output_sha256')!=sha(q['output_image']):raise ValueError('Original judged output hash differs')
                if meta.get('target_visible_to_student') is not False or meta.get('input_image_count')!=1:raise ValueError('Student image visibility provenance differs')
                if (q.get('status')!='image_verified_pending_final_audit'
                        or q.get('code_sha256')!=hashlib.sha256(code.encode()).hexdigest()
                        or q.get('task_id')!=meta['task_id'] or q.get('mode')!=mode):
                    raise ValueError('new_quality_provenance_missing')
                original=q.get('instruction')
                if not isinstance(original,str) or not original.strip():raise ValueError('original_instruction_missing')
                if instruction and instruction!=original:raise ValueError('original_instruction_provenance_conflict')
                if row['instruction']!=PROMPT.format(instruction=original):raise ValueError('new_original_prompt_mismatch')
                if sha(Path(q['source_image']))!=sha(Path(row['image'])):raise ValueError('new_source_provenance_mismatch')
                instruction=original
            if not instruction:raise ValueError('original_instruction_missing')
            task_id=meta.get('task_id','')
            if task_id.startswith('magicbrush_'):
                family='magicbrush/'+task_id.split('_')[2]
                if family in groups:raise ValueError('protected_magicbrush_session')
            original_source=Path(row['image']);original_source=original_source if original_source.is_absolute()else ROOT/original_source
            source_sha=sha(original_source);source=OUT/'images'/(source_sha+original_source.suffix)
            with source_lock:
                if not source.exists():
                    temporary=source.with_suffix('.tmp');shutil.copyfile(original_source,temporary)
                    if sha(temporary)!=source_sha:raise ValueError('staged_source_hash_mismatch')
                    os.replace(temporary,source)
            with source_lock:
                cached=source_cache.get(str(source))
            if cached is None:
                cached=image_keys(source)
                with source_lock:source_cache[str(source)]=cached
            exact,near=cached
            if exact in exact_protected:raise ValueError('protected_RGB_source')
            if any((near^value).bit_count()<=4 for value in near_protected):raise ValueError('near_duplicate_quarantine')
            normalized={**row,'system':SYSTEM,'instruction':PROMPT.format(instruction=instruction),
                        'image':str(source),'meta':{**meta,'mode':mode,'original_instruction':instruction}}
            batch=encode(get_processor(),normalized,'cpu',True,8192,1.,1.)
            if batch is None:raise ValueError('context_overflow')
            tokens=int((batch['labels']!=-100).sum());context=int(batch['input_ids'].shape[1])
            if not 0<tokens<=6144:raise ValueError('assistant_output_budget')
            del batch
            with tempfile.TemporaryDirectory(dir=OUT/'work')as work:
                first=run_code(code,source,Path(work)/'first.png')
                second=run_code(code,source,Path(work)/'second.png')
                entry['execution_failures']=[r for r in [first,second]if r.get('status')!='passed']
                # Retry an infrastructure/runner failure once; never select between
                # different successful images or regenerate a teacher answer.
                if first.get('status')!='passed':first=run_code(code,source,Path(work)/'first_retry.png')
                if second.get('status')!='passed':second=run_code(code,source,Path(work)/'second_retry.png')
                if first.get('status')!='passed'or second.get('status')!='passed':raise ValueError('replay_execution_failed')
                from PIL import Image
                with Image.open(first['output'])as a,Image.open(second['output'])as b:
                    if a.mode!='RGB'or a.size!=b.size or a.tobytes()!=b.tobytes():raise ValueError('non_deterministic_RGB_replay')
                    with Image.open(source)as original:
                        if a.size!=original.size:raise ValueError('training_output_geometry_changed')
                    changed=hashlib.sha256(str(a.size).encode()+a.tobytes()).hexdigest()!=exact
                    if not changed:raise ValueError('replay_no_op')
                    replay_sha=hashlib.sha256(a.tobytes()).hexdigest()
                    with Image.open(q['output_image'])as judged:
                        if a.size!=judged.size or a.tobytes()!=judged.convert('RGB').tobytes():raise ValueError('Replay differs from originally judged output')
            destination=source
            with source_lock:
                if not destination.exists():
                    temporary=destination.with_suffix('.tmp');shutil.copyfile(source,temporary)
                    if sha(temporary)!=source_sha:raise ValueError('staged_source_hash_mismatch')
                    os.replace(temporary,destination)
            normalized['image']=str(destination.resolve())
            normalized['meta'].update(source_sha256=source_sha,source_rgb_sha256=exact,
                                     deterministic_replay_rgb_sha256=replay_sha,assistant_tokens=tokens)
            entry.update(status='eligible_pending_full_test_protection',assistant_tokens=tokens,context_tokens=context,
                         source_sha256=source_sha,source_rgb_sha256=exact)
            return entry,normalized
        except Exception as exc:
            entry.update(reason=str(exc)[:250],error_type=type(exc).__name__)
            return entry,None
    def durable_one(pair):
        entry,row=one(pair)
        if entry is not None:
            number,original=pair
            write(spool/f'{number:08d}.json',{'input_index':number,'id':original['id'],
                  'raw_sha256':raw_digest(original),'entry':entry,'normalized':row})
        return entry,row
    with (OUT/'audit.jsonl').open('a'if args.resume else'w',buffering=1)as audit_file,(OUT/'eligible_unfrozen.jsonl').open('a'if args.resume else'w',buffering=1)as train:
        with ThreadPoolExecutor(max_workers=args.workers)as pool:
            futures=[pool.submit(durable_one,pair)for pair in enumerate(raw)]
            for future in as_completed(futures):
                entry,row=future.result()
                if entry is None:continue
                if row:
                    if row['id']not in eligible:
                        eligible[row['id']]=row;train.write(json.dumps(row,ensure_ascii=False)+'\n')
                audit_entries[entry['input_index']]=entry
                counts[entry['status']]+=1
                if entry.get('reason'):counts['reason:'+entry['reason']]+=1
                audit_file.write(json.dumps(entry,ensure_ascii=False)+'\n')
                if sum(counts[k]for k in ['excluded','eligible_pending_full_test_protection'])%100==0:
                    state={'state':'running','input_rows':len(raw),'counts':dict(counts),'full_test_protection':coverage,'elapsed_seconds':time.time()-start,
                           'audit_version':5,'workers':args.workers,'durable_completed_rows':len(audit_entries)}
                    write(OUT/'status.json',state);print(json.dumps(state),flush=True)
    if len(audit_entries)!=len(raw):raise ValueError('Audit did not cover every immutable input row')
    indices={row['id']:i for i,row in enumerate(raw)}
    final_rows,duplicates=ordered_dedup(list(eligible.values()),indices)
    for identity in duplicates:
        audit_entries[indices[identity]].update(status='excluded',reason='duplicate_supervision')
    if all(coverage.values()):
        for row in final_rows:
            row['meta'].update(final_qualified=True, paper_audit_version=5)
    # Completion order must not change final sampling order or duplicate choice.
    for filename in ['audit.jsonl','eligible_unfrozen.jsonl']:
        path=OUT/filename;shutil.copyfile(path,path.with_suffix('.before_v4_final_'+str(time.time_ns())+'.jsonl'))
    (OUT/'audit.jsonl').write_text(''.join(json.dumps(audit_entries[i],ensure_ascii=False)+'\n'for i in sorted(audit_entries)))
    (OUT/'eligible_unfrozen.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in final_rows))
    counts=collections.Counter()
    for r in audit_entries.values():
        counts[r['status']]+=1
        if r.get('reason'):counts['reason:'+r['reason']]+=1
    eligible_rows=len(final_rows)
    state={'state':'audit_complete','input_rows':len(raw),'counts':dict(counts),'full_test_protection':coverage,
           'eligible_sha256':sha(OUT/'eligible_unfrozen.jsonl'),'all_tests_protected':all(coverage.values()),
           'training_started':False,'final_frozen':False,'elapsed_seconds':time.time()-start,
           'audit_version':5,'script_sha256':sha(Path(__file__)),'workers':args.workers,
           'completion_order':'original input order; duplicate supervision keeps first input',
           'conclusive_previous_failures_preserved':True,
           'delta_only':True,'input_manifest_sha256':sha(args.input_manifest),
           'base_training_sha256':input_manifest['current_train_sha256'],
           'no_teacher_or_judge_calls':True,'active_training_unchanged':True}
    # A partial GEdit export cannot establish final-paper decontamination.
    # A later finalizer must recheck complete holdouts before publishing train.jsonl.
    if all(coverage.values()) and eligible_rows:
        (OUT/'eligible_unfrozen.jsonl').rename(OUT/'train.jsonl')
        state.update(final_frozen=True,training_rows=eligible_rows,train_sha256=state['eligible_sha256'],
                     planned_epochs=2,accumulation=2,planned_optimizer_steps=eligible_rows)
        rows=[json.loads(x)for x in (OUT/'train.jsonl').read_text().splitlines()]
        state['one_pass_assistant_tokens']=sum(r['meta']['assistant_tokens']for r in rows)
        state['datasets']=dict(collections.Counter(r['meta'].get('dataset',r.get('task','unknown'))for r in rows))
        state['modes']=dict(collections.Counter(r['meta']['mode']for r in rows))
        state['fresh_qualified_rows']=sum(indices[r['id']]>=len(legacy) for r in rows)
        state['legacy_qualified_rows']=eligible_rows-state['fresh_qualified_rows']
        state['production_versions']=dict(collections.Counter(input_manifest['records'][r['id']]['production_version']for r in rows))
        state['unique_source_rgb_images']=len({r['meta']['source_rgb_sha256'] for r in rows})
        write(OUT/'manifest.json',state)
    write(OUT/'status.json',state);print(json.dumps(state),flush=True)


if __name__=='__main__':main()
