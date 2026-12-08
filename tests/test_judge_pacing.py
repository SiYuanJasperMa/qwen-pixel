from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import pytest

from qwen4_pixel.judge_pacing import JudgeRequestPacer


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def test_pacing_preserves_reply_and_passes_arguments():
    clock = Clock()
    pacer = JudgeRequestPacer(2, 15, clock=lambda: clock.now, sleep=clock.sleep)
    reply = ('raw reply', {'finish': 'completed'})
    calls = []

    def native(*args, **kwargs):
        calls.append((clock.now, args, kwargs))
        return reply

    call = pacer.wrap(native)
    assert call('model', max_output_tokens=2048) is reply
    assert call('model', max_output_tokens=2048) is reply
    assert calls == [(0, ('model',), {'max_output_tokens': 2048}),
                     (2, ('model',), {'max_output_tokens': 2048})]


def test_confirmed_rejection_defers_next_call_without_replaying():
    clock = Clock()
    pacer = JudgeRequestPacer(2, 15, clock=lambda: clock.now, sleep=clock.sleep)
    calls = []

    def rejected():
        calls.append(clock.now)
        raise RuntimeError('Raw-chat error {"code": 4055, "error": "Too many requests"}')

    with pytest.raises(RuntimeError):
        pacer.wrap(rejected)()
    assert calls == [0]
    pacer.wrap(lambda: calls.append(clock.now))()
    assert calls == [0, 15]


def test_other_errors_do_not_trigger_provider_backoff():
    clock = Clock()
    pacer = JudgeRequestPacer(2, 15, clock=lambda: clock.now, sleep=clock.sleep)

    def invalid():
        raise RuntimeError('invalid judge response')

    with pytest.raises(RuntimeError):
        pacer.wrap(invalid)()
    pacer.wait()
    assert clock.now == 2


def test_parallel_workers_share_the_request_interval():
    pacer = JudgeRequestPacer(.03, 0)
    call = pacer.wrap(time.monotonic)
    with ThreadPoolExecutor(max_workers=3) as pool:
        starts = sorted(pool.map(lambda _: call(), range(3)))
    assert all(b - a >= .025 for a, b in zip(starts, starts[1:]))


def test_actual_judge_uses_paced_call_and_keeps_frozen_arguments(tmp_path, monkeypatch):
    from PIL import Image
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('paced_radar', root / 'benchmark_radar/run.py')
    radar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(radar)
    source = tmp_path / 'source.png'
    output = tmp_path / 'output.png'
    Image.new('RGB', (2, 2), 'white').save(source)
    Image.new('RGB', (2, 2), 'red').save(output)
    clock = Clock()
    calls = []

    def original(*args, **kwargs):
        raise AssertionError('The unpaced API must not be called')

    monkeypatch.setitem(sys.modules, 'api_probe', types.SimpleNamespace(native_call=original))

    def native(*args, **kwargs):
        calls.append((clock.now, args, kwargs))
        return json.dumps({'instruction_adherence': 4, 'preservation': 4,
                           'visual_quality': 4, 'target_extent_score': 4,
                           'target_extent_complete': True}), {'finish_reason': 'completed'}

    radar.JUDGE_NATIVE_CALL = JudgeRequestPacer(2, 15, clock=lambda: clock.now,
                                               sleep=clock.sleep).wrap(native)
    task = {'image': str(source), 'instruction': 'Make the image red',
            'source_sha256': radar.sha(source)}
    plan = {'judge_model': 'GPT-5.6-Sol'}
    assert radar.judge(task, str(output), plan, tmp_path)['image_pass'] is True
    assert radar.judge(task, str(output), plan, tmp_path)['image_pass'] is True
    assert [r[0] for r in calls] == [0, 2]
    for _, args, kwargs in calls:
        assert args[0] == plan['judge_model']
        assert kwargs['max_output_tokens'] == 2048
        assert kwargs['reasoning_effort'] == 'low'
        assert kwargs['image_first'] is True
        assert kwargs['prompt_template'] == radar.JUDGE_PROMPT
        assert len(kwargs['extra_images']) == 1

    cached = tmp_path / 'saved.raw.json'
    radar.judge(task, str(output), plan, tmp_path, cached)
    before = len(calls)
    assert radar.judge(task, str(output), plan, tmp_path, cached)['image_pass'] is True
    assert len(calls) == before
    changed = tmp_path / 'changed.png'
    Image.new('RGB', (2, 2), 'blue').save(changed)
    with pytest.raises(ValueError, match='another source or output'):
        radar.judge(task, str(changed), plan, tmp_path, cached)
    assert len(calls) == before


@pytest.mark.parametrize('value', [-1, float('inf'), float('nan')])
def test_invalid_pacing_is_rejected(value):
    with pytest.raises(ValueError):
        JudgeRequestPacer(value, 15)
