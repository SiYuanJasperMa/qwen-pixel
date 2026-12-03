import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('resume_schedule', REPO / 'train/full_sft_resume_schedule.py')
schedule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(schedule)

RESUME, TARGET, STEPS_PER_EPOCH = 2515, 7545, 2515


def test_warm_restart_reaches_peak_then_decays_to_ten_percent():
    peak, warmup = 5e-6, 30
    first = schedule.warm_restart_lr(RESUME + 1, RESUME, TARGET, peak, warmup)
    assert first == pytest.approx(peak / warmup, rel=1e-6)
    at_warmup = schedule.warm_restart_lr(RESUME + warmup, RESUME, TARGET, peak, warmup)
    expected = peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * warmup / (TARGET - RESUME))))
    assert at_warmup == pytest.approx(expected)
    assert schedule.warm_restart_lr(TARGET, RESUME, TARGET, peak, warmup) == pytest.approx(peak * .1)
    values = [schedule.warm_restart_lr(s, RESUME, TARGET, peak, warmup) for s in range(RESUME + warmup, TARGET + 1)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_warm_restart_rejects_steps_outside_continuation():
    for step in (RESUME, RESUME - 1, TARGET + 1):
        with pytest.raises(ValueError):
            schedule.warm_restart_lr(step, RESUME, TARGET, 5e-6, 30)
    with pytest.raises(ValueError):
        schedule.warm_restart_lr(RESUME + 1, RESUME, TARGET, 5e-6, 0)


def test_continuation_nodes_cover_half_epochs_after_resume():
    assert schedule.continuation_nodes(STEPS_PER_EPOCH, 3, RESUME) == [3773, 5030, 6288, 7545]
    assert schedule.continuation_nodes(STEPS_PER_EPOCH, 5, TARGET, fractions=(3.5, 4., 4.5)) == [8803, 10060, 11318, 12575]
    with pytest.raises(ValueError):
        schedule.continuation_nodes(STEPS_PER_EPOCH, 1, RESUME)
    with pytest.raises(ValueError):
        schedule.continuation_nodes(STEPS_PER_EPOCH, 5, TARGET)


def test_sampler_validation_requires_complete_permutation():
    index = list(range(20120))
    random.Random(0).shuffle(index)
    assert len(schedule.validate_sampler(index, 20120, 20120)) == 64
    with pytest.raises(ValueError):
        schedule.validate_sampler(index, 20119, 20120)
    with pytest.raises(ValueError):
        schedule.validate_sampler(index[:-1], 20119, 20120)
    duplicate = index[:-1] + [index[0]]
    with pytest.raises(ValueError):
        schedule.validate_sampler(duplicate, 20120, 20120)


def test_restored_rng_makes_next_epoch_deterministic_and_new():
    first = list(range(20120))
    rng = random.Random(42)
    rng.shuffle(first)
    saved = rng.getstate()
    a = list(first)
    random.setstate(saved)
    sha_a = schedule.shuffle_next_epoch(a)
    b = list(first)
    random.setstate(saved)
    sha_b = schedule.shuffle_next_epoch(b)
    assert sha_a == sha_b and a == b
    assert sha_a != hashlib.sha256(json.dumps(first).encode()).hexdigest()
    assert sorted(a) == list(range(20120))
    assert schedule.sampler_fingerprint(a) == schedule.sampler_fingerprint(b)
    assert schedule.sampler_fingerprint(a) != schedule.sampler_fingerprint(first)
    assert schedule.sampler_fingerprint(a) < 2 ** 53


def test_source_identity_fails_closed():
    good = {'data_sha256': 'd', 'world_size': 8, 'global_batch': 8, 'all_parameters_trainable': True,
            'initialized_from_adapter': False, 'master_dtype': 'float32', 'step': RESUME, 'dataset_rows': 20120}
    assert schedule.verify_source_identity(good, expected_data_sha256='d', world_size=8, resume_step=RESUME)
    for key, value in [('master_dtype', 'bfloat16'), ('step', 2514), ('world_size', 4),
                       ('initialized_from_adapter', True), ('data_sha256', 'other')]:
        with pytest.raises(ValueError, match=key):
            schedule.verify_source_identity({**good, key: value}, expected_data_sha256='d', world_size=8, resume_step=RESUME)
