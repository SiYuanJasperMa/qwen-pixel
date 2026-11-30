"""Run a reviewable command with a persistent lifecycle and exit-code receipt."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state', required=True)
    p.add_argument('--supervise', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('An explicit command is required')
    state_path = Path(args.state)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    command_hash = hashlib.sha256(json.dumps(command).encode()).hexdigest()
    def save(value):
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        os.replace(temporary, state_path)
    if not args.supervise:
        if state_path.exists():
            saved = json.loads(state_path.read_text())
            if saved.get('status') in ['starting', 'running'] and Path('/proc', str(saved.get('supervisor_pid'))).exists():
                raise RuntimeError('Managed command already has a live supervisor')
            raise RuntimeError('Previous lifecycle receipt exists; diagnose before relaunching')
        log = state_path.with_suffix('.log')
        with log.open('ab') as stream:
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), '--state', str(state_path), '--supervise', '--', *command],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps({'accepted': True, 'supervisor_pid': proc.pid, 'state': str(state_path), 'log': str(log), 'command': command}), flush=True)
        return
    receipt = {'command': command, 'command_sha256': command_hash, 'status': 'starting',
               'supervisor_pid': os.getpid(), 'started_at': time.time()}
    save(receipt)
    try:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        receipt.update(status='running', child_pid=child.pid)
        save(receipt)
        code = child.wait()
        receipt.update(status='complete' if code == 0 else 'failed', exit_code=code, ended_at=time.time())
    except Exception as exc:
        receipt.update(status='failed', exit_code=-1, error_type=type(exc).__name__, error=str(exc)[:800], ended_at=time.time())
    save(receipt)
    print(json.dumps(receipt), flush=True)

if __name__ == '__main__':
    main()
