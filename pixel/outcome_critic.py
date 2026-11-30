"""Shared image-outcome critic without distributing API credentials to GPU workers."""
import hashlib
import json
import os
from pathlib import Path
import time

PROTOCOL='paper_gpt56sol_two_image_low_v3'


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(source,edited,instruction):
    return hashlib.sha256(json.dumps({'source':file_hash(source),'edited':file_hash(edited),
        'instruction':instruction,'protocol':PROTOCOL},sort_keys=True).encode()).hexdigest()


def queued_judge(directory,source,edited,instruction,timeout=1800):
    directory=Path(directory);key=identity(source,edited,instruction)
    request=directory/'requests'/(key+'.json');response=directory/'responses'/(key+'.json')
    request.parent.mkdir(parents=True,exist_ok=True)
    if not request.exists():
        value={'key':key,'protocol':PROTOCOL,'source':str(Path(source).resolve()),'edited':str(Path(edited).resolve()),
               'instruction':instruction,'source_sha256':file_hash(source),'output_sha256':file_hash(edited),
               'created':time.time()}
        temp=request.with_suffix('.'+str(os.getpid())+'.tmp');temp.write_text(json.dumps(value,indent=2));os.replace(temp,request)
    deadline=time.monotonic()+timeout
    while not response.exists():
        if time.monotonic()>deadline:raise TimeoutError('Outcome critic did not return a valid grade; keep judge pending')
        time.sleep(1)
    value=json.loads(response.read_text())
    if value.get('key')!=key or value.get('judge_protocol')!=PROTOCOL:
        raise ValueError('Outcome critic response identity mismatch')
    from .reward import score_judgment
    scores={**value['judge'],'pass':value['image_pass'],'rubric_version':'full_visible_target_v1'}
    result=score_judgment(scores)
    result.update(critic_protocol=PROTOCOL,critic_key=key,critic_model=value['judge_model'])
    return result
