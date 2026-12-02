"""Replace only the stale quality waiter after all model calls have finished."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--manifest', type=Path, required=True); a = p.parse_args()
    config = read(a.manifest); root = Path(config['project']); base = root/'benchmarks/five_suite_20261128'
    previous = read(config['previous_campaign']); replacement = read(config['replacement_campaign'])
    output = Path(previous['eval_output']); state = Path(config['state']); full = Path(previous['train_output'])
    if state.exists():
        raise ValueError('Existing recovery state: diagnose before another launch')
    deadline = time.time()+8*3600
    while time.time() < deadline:
        if read(root/'TRAINING_POLICY.json').get('full_sft_27b_authorized') is not True:
            raise RuntimeError('Full SFT authorization withdrawn')
        if list(full.glob('model_ready_rank*.json')) or (full/'metrics.jsonl').exists():
            write(state, {'stage':'existing_training_detected_no_restart','updated':time.time()}); return
        generation = read(output/'generation_summary.json'); terminal = read(output/'generation_exit.json')
        old_state = read(previous['campaign_state'])
        if (generation.get('complete') and generation.get('recorded') == 200
                and terminal.get('exit_code') == 0 and old_state.get('stage') == 'waiting_lora_epoch1_quality'):
            break
        write(state, {'stage':'waiting_original_generation','generated':generation.get('recorded',0),
                      'scheduled':200,'updated':time.time()})
        time.sleep(20)
    else:
        raise TimeoutError('Original generation did not finish; no process stopped')
    tasks_path = base/'inputs/editval200_v1/tasks.jsonl'
    if read(output/'eval_run.json')['tasks_sha256'] != hashlib.sha256(tasks_path.read_bytes()).hexdigest():
        raise ValueError('Frozen task identity mismatch')
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines()]
    for task in tasks:
        result = read(output/'cases'/task['id']/'result.json')
        if (result.get('source_sha256') != task['source_sha256']
                or result.get('instruction') != task['instruction']):
            raise ValueError('Completed generation input mismatch')
    pid = old_state['pid']
    command = (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')
    if (str(Path(config['previous_campaign'])) not in command
            or not any('run_full_sft_campaign.py' in part for part in command)):
        raise ValueError('Stale quality waiter PID no longer matches its exact campaign')
    if read(previous['campaign_state']).get('stage') != 'waiting_lora_epoch1_quality':
        raise RuntimeError('Previous campaign left its quality stage; no stop performed')
    parent = Path(config['previous_parent_lifecycle'])
    if read(parent).get('status') != 'running':
        raise ValueError('Previous quality waiter has no live parent receipt')
    # Generation is complete and the old controller is only reading scores.
    # The independent grader and the GPU platform Job remain running.
    requested = time.time(); os.kill(pid, signal.SIGTERM)
    write(state, {'stage':'old_quality_waiter_stop_requested','pid':pid,'model_calls_repeated':0,
                  'completed_generation':200,'inflight_model_calls':0,'requested_at':requested})
    exit_deadline = time.time()+60
    while time.time() < exit_deadline:
        receipt = read(parent)
        log = parent.with_suffix('.log').read_text()
        if (receipt.get('status') == 'failed' and receipt.get('exit_code') == 1
                and receipt.get('ended_at',0) >= requested
                and 'Full-SFT continuation exited with code -15' in log):
            break
        time.sleep(1)
    else:
        raise RuntimeError('Old quality waiter exit not proven; replacement not launched')
    if replacement.get('reuse_completed_generation') is not True:
        raise ValueError('Replacement may only consume existing model answers')
    pointer = {'run_name':replacement['run_name'],'commit_sha':replacement['code_commit'],
               'manifest':config['replacement_campaign'],'priority':'highest','planned_epochs':1,
               'model_initialization':'native pretrained base'}
    write(base/'runs/current_full_sft27_training.json', pointer)
    write(state, {'stage':'replacement_quality_and_training','model_calls_repeated':0,
                  'command':config['replacement_command'],'updated':time.time()})
    code = subprocess.call(config['replacement_command'])
    write(state, {'stage':'complete' if code == 0 else 'failed','exit_code':code,
                  'model_calls_repeated':0,'ended_at':time.time()})
    if code:
        raise RuntimeError('Replacement campaign exited with code '+str(code))


if __name__ == '__main__':
    main()
