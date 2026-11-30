"""Recover one explicitly incomplete transport response; do not repair model code."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from api_probe import native_call,parse_answer,audit,run_code,SYSTEM,PROMPT

BASE=Path(__file__).resolve().parent


def main():
    sid='editval_magicbrush_dev_5434_1'
    case=BASE/'runs/editval200_v1/GPT-6.1-Sol/cases'/sid
    old=json.loads((case/'result.json').read_text())
    if old.get('call_metadata')or(case/'visible_answer.txt').exists():raise ValueError('A completion already exists; do not call again')
    if 'InvalidChunkLength'not in old.get('error',''):raise ValueError('Not the verified transport-only failure')
    tasks=[json.loads(x)for x in (BASE/'inputs/editval200_v1/tasks.jsonl').read_text().splitlines()]
    task=next(t for t in tasks if t['id']==sid)
    source=Path(task['image'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=task['source_sha256']:raise ValueError('Source changed')
    backup=case/'transport_attempt1.json'
    if backup.exists():raise ValueError('Recovery already attempted; inspect its result')
    shutil.copyfile(case/'result.json',backup)
    row={**old,'started_at':time.time(),'transport_retry':True,'retry_reason':'incomplete stream without complete answer/usage'}
    row.pop('error',None);row.pop('error_type',None)
    text,info=native_call('GPT-6.1-Sol',source,task['instruction'],max_output_tokens=6144,
                          image_first=True,system_message=SYSTEM,prompt_template=PROMPT)
    (case/'visible_answer.txt').write_text(text)
    (case/'call_metadata.json').write_text(json.dumps(info,indent=2))
    row['call_metadata']=info
    try:
        code=parse_answer(text)['executable_code'];audit(code)
        (case/'program.py').write_text(code)
        execution=run_code(code,source,case/'edited.png')
        row.update(parsed=True,execution=execution,image=execution.get('output'),
                   status='generated_pending_score'if execution.get('output')else'execution_failed')
    except Exception as exc:
        row.update(status='method_or_service_error',error_type=type(exc).__name__,error=str(exc)[:500])
    row['finished_at']=time.time()
    temp=case/'result.transport.tmp';temp.write_text(json.dumps(row,ensure_ascii=False,indent=2));os.replace(temp,case/'result.json')
    print(json.dumps({'case':sid,'status':row['status'],'complete_answer_saved':True}),flush=True)


if __name__=='__main__':main()
