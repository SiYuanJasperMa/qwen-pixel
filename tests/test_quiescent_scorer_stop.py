import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('scorer_stop',ROOT/'scripts/stop_quiescent_scorer.py')
stop=importlib.util.module_from_spec(spec);spec.loader.exec_module(stop)


def test_only_exact_owned_command_can_be_signaled():
    command=['python','scorer.py','--workers','2']
    assert stop.owned(command,command)
    assert not stop.owned(['python','another.py'],command)
    assert stop.owned(command,['env','PYTHONDONTWRITEBYTECODE=1',*command])
    assert not stop.owned(['python','another.py'],['env','PYTHONDONTWRITEBYTECODE=1',*command])


def test_active_request_lock_is_distinguished_from_singleton(tmp_path):
    cache=tmp_path/'cache';cache.mkdir();key=cache/'reply.lock';key.touch()
    singleton=tmp_path/'singleton.lock';singleton.touch()
    fds=tmp_path/'proc/9/fd';fds.mkdir(parents=True)
    (fds/'3').symlink_to(key);(fds/'4').symlink_to(singleton)
    assert stop.active_cache_locks(tmp_path/'proc',9,cache)==[str(key)]
    (fds/'3').unlink()
    assert stop.active_cache_locks(tmp_path/'proc',9,cache)==[]
