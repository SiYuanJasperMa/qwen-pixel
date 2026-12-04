"""Run the reviewable Qwen4 zero-shot, SFT and final comparison commands."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import authorization, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    project = Path(manifest['project'])
    authorization(project, 'zero_shot')
    authorization(project, 'sft')
    state_path = Path(manifest['state'])
    if state_path.exists():
        raise ValueError('Campaign already has a state; inspect before relaunching')
    state = {'model_id': manifest['model_id'], 'code_commit': manifest['code_commit'],
             'stage': 'waiting_prerequisites', 'started_at': time.time(), 'stages': []}
    while True:
        authorization(project, 'zero_shot')
        authorization(project, 'sft')
        failures = []
        ready = []
        for name, path in manifest['prerequisites'].items():
            path = Path(path)
            status = json.loads(path.read_text()) if path.exists() else {}
            if status.get('stage') == 'failed' or status.get('status') == 'failed':
                failures.append({'name': name, 'status': status})
            ready.append(status.get('stage') == 'complete' or
                         name == 'model' and status.get('revision') == manifest['model_revision'])
        state['updated_at'] = time.time()
        write(state_path, state)
        if failures:
            state.update(stage='prerequisite_failed', failures=failures)
            write(state_path, state)
            raise RuntimeError('Qwen4 prerequisites failed; preserved originals, no automatic replay')
        if all(ready):
            break
        time.sleep(20)
    for stage in manifest['commands']:
        entry = {'name': stage['name'], 'command': stage['argv'],
                 'started_at': time.time(), 'status': 'starting'}
        state.update(stage=stage['name'], updated_at=time.time())
        state['stages'].append(entry)
        write(state_path, state)
        with Path(stage['log']).open('xb') as log:
            child = subprocess.Popen(stage['argv'], stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            entry.update(status='running', child_pid=child.pid)
            write(state_path, state)
            code = child.wait()
        entry.update(exit_code=code, status='complete' if code == 0 else 'failed',
                     ended_at=time.time())
        state['updated_at'] = time.time()
        write(state_path, state)
        if code:
            state['stage'] = 'failed'
            write(state_path, state)
            raise RuntimeError('Campaign stage failed: ' + stage['name'])
    state.update(stage='complete', completed_at=time.time())
    write(state_path, state)


if __name__ == '__main__':
    main()
