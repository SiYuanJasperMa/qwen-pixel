"""Replace only the current owned dashboard publisher at its sleep boundary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise ValueError('Stop receipt exists; inspect it before any further action')
    plan = json.loads(args.plan.read_text())
    lifecycle_path = args.plan.parent / plan['dashboard_publisher_lifecycle']
    life = json.loads(lifecycle_path.read_text())
    command = life['command']
    if hashlib.sha256(json.dumps(command).encode()).hexdigest() != life['command_sha256']:
        raise ValueError('Lifecycle command hash differs')
    actual_command = command[:]
    if actual_command[:1] == ['env']:
        actual_command = actual_command[1:]
        while actual_command and '=' in actual_command[0]:
            actual_command.pop(0)
    if (life['status'] != 'running' or len(actual_command) < 2
            or Path(actual_command[1]).name != 'publish_paper_dashboard.py'):
        raise ValueError('Only the current running dashboard publisher is allowed')
    pid = life['child_pid']
    pidfd = os.pidfd_open(pid)
    result = {'lifecycle': str(lifecycle_path), 'pid': pid,
              'command_sha256': life['command_sha256'], 'signal_sent': False,
              'requested_at': time.time(), 'reason': 'replace_dashboard_release'}
    try:
        deadline = time.monotonic() + 25
        while True:
            argv = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if argv != actual_command:
                raise ValueError('Publisher identity changed; no signal sent')
            wchan = (Path('/proc') / str(pid) / 'wchan').read_text().strip()
            if wchan in ('hrtimer_nanosleep', 'do_nanosleep'):
                break
            if time.monotonic() >= deadline:
                result.update(status='kept_running', reason='not_at_sleep_boundary')
                args.receipt.write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps(result), flush=True)
                return 2
            time.sleep(.1)
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        result.update(signal_sent=True, sleep_boundary=wchan)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            exited = bool(select.select([pidfd], [], [], 0)[0])
            final = json.loads(lifecycle_path.read_text())
            if exited and final.get('exit_code') is not None:
                break
            time.sleep(.05)
        result.update(process_exited=exited,
                      raw_lifecycle_status=final['status'],
                      raw_exit_code=final.get('exit_code'), finished_at=time.time())
        result['status'] = 'stopped' if exited and final.get('exit_code') is not None else 'stop_pending'
        args.receipt.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        return 0 if result['status'] == 'stopped' else 2
    finally:
        os.close(pidfd)


if __name__ == '__main__':
    raise SystemExit(main())
