import importlib.util
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('memory_watcher', REPO / 'scripts/watch_full_sft_vllm.py')
watcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watcher)


def test_small_background_context_does_not_block_sufficient_capacity():
    budget = watcher.gpu_memory_budget(97871, 93808)
    assert budget['ready'] is True
    assert budget['required_free_mib'] == 92090
    assert budget['vllm_memory_fraction'] == .92
    assert budget['headroom_mib'] == 2048


def test_requested_budget_requires_additional_headroom():
    assert watcher.gpu_memory_budget(97871, 91000)['ready'] is False
    assert watcher.gpu_memory_budget(97871, 92089)['ready'] is False
    assert watcher.gpu_memory_budget(97871, 92090)['ready'] is True


@pytest.mark.parametrize('total,free', [(0,0),(-1,0),(97871,-1),(97871,97872)])
def test_invalid_gpu_snapshots_fail_closed(total,free):
    with pytest.raises(ValueError):
        watcher.gpu_memory_budget(total,free)
