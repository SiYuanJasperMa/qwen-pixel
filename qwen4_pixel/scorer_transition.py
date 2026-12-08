"""Wait for prior scorer processes and their supervised exit receipts before taking ownership."""
import json
from pathlib import Path
import time


def terminated(lifecycle, proc=Path('/proc')):
    if lifecycle.get('status') not in {'complete', 'failed'} or type(lifecycle.get('exit_code')) is not int:
        return False
    pid = lifecycle.get('child_pid')
    path = proc / str(pid) / 'cmdline'
    try:
        argv = path.read_bytes().decode().rstrip('\0').split('\0')
    except FileNotFoundError:
        return True
    expected = list(lifecycle.get('command', []))
    if expected and Path(expected[0]).name == 'env':
        expected = expected[1:]
        while expected and '=' in expected[0]:
            expected = expected[1:]
    return argv != expected


def wait_for_previous_scorers(paths):
    while paths:
        pending = [str(path) for path in paths
                   if not terminated(json.loads(path.read_text()))]
        if not pending:
            return
        print(json.dumps({'stage': 'waiting_for_previous_scorers',
                          'lifecycles': pending, 'at': time.time()}), flush=True)
        time.sleep(10)
