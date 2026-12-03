"""Pure schedule and restore-validation helpers for full-SFT continuation.

No torch import: these are unit-tested on CPU and shared by the resume trainer.
"""
from __future__ import annotations
import hashlib
import json
import math
import random


def warm_restart_lr(step, resume_step, target_steps, peak_lr, warmup_steps):
    """Linear warmup then cosine decay to 10% of peak over the remaining updates."""
    progress = step - resume_step
    remaining = target_steps - resume_step
    if remaining <= 0 or not 0 < progress <= remaining:
        raise ValueError(f'Step {step} outside continuation range ({resume_step}, {target_steps}]')
    if warmup_steps <= 0 or peak_lr <= 0:
        raise ValueError('Warmup and peak learning rate must be positive')
    warmup = min(1., progress / warmup_steps)
    return peak_lr * warmup * (.1 + .9 * .5 * (1. + math.cos(math.pi * progress / remaining)))


def continuation_nodes(steps_per_epoch, planned_passes, resume_step, fractions=(1.5, 2., 2.5)):
    """Half-epoch fractions inside the continuation plus the final step."""
    if not isinstance(planned_passes, int) or planned_passes <= resume_step // steps_per_epoch:
        raise ValueError('Continuation must add at least one full pass')
    target = steps_per_epoch * planned_passes
    nodes = {math.ceil(steps_per_epoch * f) for f in fractions}
    nodes.discard(resume_step)
    if any(n <= resume_step or n > target for n in nodes):
        raise ValueError('Checkpoint fractions must lie strictly inside the continuation')
    return sorted(nodes | {target})


def validate_sampler(index, cursor, dataset_rows):
    """Require a complete, fully consumed permutation before the next epoch shuffle."""
    if len(index) != dataset_rows or sorted(index) != list(range(dataset_rows)):
        raise ValueError('Saved sampler index is not a permutation of the dataset')
    if cursor != len(index):
        raise ValueError(f'Expected a fully consumed pass, found cursor {cursor} of {len(index)}')
    return hashlib.sha256(json.dumps(index).encode()).hexdigest()


def shuffle_next_epoch(index, rng=random):
    """Shuffle in place with the restored Python RNG so every rank agrees."""
    rng.shuffle(index)
    return hashlib.sha256(json.dumps(index).encode()).hexdigest()


def sampler_fingerprint(index):
    """Order-sensitive integer below 2**53 so eight ranks can compare it exactly."""
    return sum((i + 1) * v for i, v in enumerate(index)) % (2 ** 53 - 1)


def verify_source_identity(source, *, expected_data_sha256, world_size, resume_step):
    """Fail closed unless the saved run matches the frozen comparison recipe."""
    checks = {
        'data_sha256': source.get('data_sha256') == expected_data_sha256,
        'world_size': source.get('world_size') == world_size,
        'global_batch': source.get('global_batch') == world_size,
        'all_parameters_trainable': source.get('all_parameters_trainable') is True,
        'initialized_from_adapter': source.get('initialized_from_adapter') is False,
        'master_dtype': source.get('master_dtype') == 'float32',
        'step': source.get('step') == resume_step,
        'dataset_rows': isinstance(source.get('dataset_rows'), int) and source['dataset_rows'] > 0,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f'Resume source identity mismatch: {failed}')
    return checks
