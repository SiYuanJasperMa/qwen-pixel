"""Stop only an owned, identified RL actor tree and preserve its supervisor receipt."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lifecycle', required=True)
    args = parser.parse_args()
    path = Path(args.lifecycle)
    life = json.loads(path.read_text())
    root = life['child_pid']
    script = life['command'][-1]
    command = Path(f'/proc/{root}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if life['status'] != 'running' or not script.endswith('/rl_grpo_r128.sh') or script not in command:
        raise ValueError('The recorded live RL actor was not found')
    edges = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True)
    selected = {root}
    pairs = [tuple(map(int, line.split())) for line in edges.splitlines()]
    for _ in range(12):
        more = {pid for pid, parent in pairs if parent in selected}
        if more <= selected:
            break
        selected.update(more)
    if life['supervisor_pid'] in selected or len(selected) > 100:
        raise ValueError('Unexpected actor process scope')
    sent = []
    for pid in sorted(selected - {root}) + [root]:
        try:
            os.kill(pid, signal.SIGTERM)
            sent.append(pid)
        except ProcessLookupError:
            pass
    print(json.dumps({'requested': True, 'root': root, 'signaled_pids': sent}), flush=True)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        fresh = json.loads(path.read_text())
        if fresh.get('status') in ('complete', 'failed') and fresh.get('exit_code') is not None:
            print(json.dumps({'actor_lifecycle': fresh}), flush=True)
            return
        time.sleep(1)
    raise RuntimeError('Stop requested; actor terminal receipt is not yet verified')


if __name__ == '__main__':
    main()
