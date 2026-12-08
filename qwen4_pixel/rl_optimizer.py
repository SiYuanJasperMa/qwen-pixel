"""Keep standard AdamW moment tensors on CPU outside the optimizer step."""
from types import MethodType

MOMENTS = ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq')


def base_optimizer(optimizer):
    import torch
    while not isinstance(optimizer, torch.optim.AdamW):
        if not hasattr(optimizer, 'optimizer'):
            raise TypeError('AdamW or an Accelerate AdamW wrapper required')
        optimizer = optimizer.optimizer
    return optimizer


def move_moments(optimizer, *, cpu):
    for parameter, state in optimizer.state.items():
        for name in MOMENTS:
            value = state.get(name)
            if value is not None:
                state[name] = value.to(device='cpu' if cpu else parameter.device)


def state_summary(optimizer):
    optimizer = base_optimizer(optimizer)
    moments = [value for state in optimizer.state.values() for name, value in state.items() if name in MOMENTS]
    return {'moment_tensors': len(moments), 'moment_bytes': sum(v.numel() * v.element_size() for v in moments),
            'all_moments_on_cpu': all(v.device.type == 'cpu' for v in moments),
            'installed': bool(getattr(optimizer, '_qwen_pixel_state_offload', False))}


def install_state_offload(optimizer):
    optimizer = base_optimizer(optimizer)
    if getattr(optimizer, '_qwen_pixel_state_offload', False):
        raise ValueError('Optimizer state offload already installed')
    if any(group.get('differentiable', False) for group in optimizer.param_groups):
        raise ValueError('Differentiable optimizer unsupported')
    original_step = optimizer.step

    def step(self, *args, **kwargs):
        move_moments(self, cpu=False)
        try:
            return original_step(*args, **kwargs)
        finally:
            move_moments(self, cpu=True)

    step._wrapped_by_lr_sched = getattr(original_step, '_wrapped_by_lr_sched', False)
    optimizer.step = MethodType(step, optimizer)
    optimizer._qwen_pixel_state_offload = True
    move_moments(optimizer, cpu=True)
    return state_summary(optimizer)
