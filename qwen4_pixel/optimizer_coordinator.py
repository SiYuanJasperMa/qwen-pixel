"""Coordinate a core AdamW optimizer and the independently owned n-gram rows.

The core gradients must already be averaged by data parallelism. Declare whether
the core parameter/gradient storage is replicated or uniquely sharded (FSDP).
This module adds clipping and rank-coordinated preflight, not a model loader,
FSDP wrapper, training loop or checkpoint exporter. Runtime failures after an
optimizer starts may leave partial updates; those steps must never be counted.
"""
import math

import torch
import torch.distributed as dist


class OptimizerStepCoordinator:
    def __init__(self, core_optimizer, owned_optimizer, *, core_layout,
                 control_group, max_grad_norm=1., chunk_elements=1_048_576):
        if not dist.is_initialized():
            raise ValueError('Initialize the independent control process group')
        if core_layout not in ('replicated', 'sharded'):
            raise ValueError('Explicitly bind replicated or uniquely sharded core gradients')
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError('A finite positive clipping threshold is required')
        if (not isinstance(chunk_elements, int) or isinstance(chunk_elements, bool)
                or chunk_elements < 1):
            raise ValueError('A positive chunk size is required')
        self.core, self.owned = core_optimizer, owned_optimizer
        if not isinstance(core_optimizer, torch.optim.AdamW):
            raise ValueError('Bind the actual core AdamW optimizer')
        self.layout, self.group = core_layout, control_group
        self.world = dist.get_world_size(control_group)
        self.max_norm, self.chunk = max_grad_norm, chunk_elements
        self.parameters = [p for g in core_optimizer.param_groups for p in g['params']]
        if not self.parameters or len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError('Core optimizer parameters must be nonempty and unique')
        if any(p is owned_optimizer.parameter for p in self.parameters):
            raise ValueError('Owned rows must be excluded from the core optimizer')
        if any(not p.requires_grad for p in self.parameters):
            raise ValueError('Frozen parameters are not a full-parameter optimizer scope')
        backend = dist.get_backend(control_group)
        if backend not in ('gloo', 'nccl'):
            raise ValueError('Use an independent Gloo or NCCL control group')
        self.device = owned_optimizer.parameter.device if backend == 'nccl' else torch.device('cpu')
        if backend == 'nccl' and self.device.type != 'cuda':
            raise ValueError('NCCL control scalars must use the current CUDA device')
        self.step_count = 0

    def _core_norm_squared(self):
        total = 0.
        for parameter in self.parameters:
            if parameter.numel() == 0:
                continue  # A real empty FSDP shard has no gradient elements.
            gradient = parameter.grad
            if gradient is None:
                raise ValueError('Missing nonempty core gradient is not a verified zero')
            if gradient.is_sparse or gradient.shape != parameter.shape:
                raise ValueError('Require dense local gradients matching core storage')
            gradient = gradient.detach().reshape(-1)
            for start in range(0, gradient.numel(), self.chunk):
                value = gradient[start:start + self.chunk].double()
                if not torch.isfinite(value).all():
                    raise FloatingPointError('Nonfinite core gradient')
                total += float(value.square().sum())
        return total / self.world if self.layout == 'replicated' else total

    def _any_error(self, error):
        flag = torch.tensor(int(error is not None), dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
        return bool(flag.item())

    @torch.no_grad()
    def step(self):
        error, local_norm = None, 0.
        try:
            for group in self.core.param_groups:
                lr = group['lr']
                if not math.isfinite(lr) or lr < 0 or lr != self.owned.lr:
                    raise ValueError('Core and owned rows require the same valid scheduled LR')
            if not math.isfinite(self.owned.lr) or self.owned.lr < 0:
                raise ValueError('Invalid owned-row scheduled LR')
            if self.owned.step_count != self.step_count:
                raise ValueError('Owned optimizer was stepped outside this coordinator')
            local_norm = self._core_norm_squared() + self.owned.gradient_norm_squared()
            if not math.isfinite(local_norm):
                raise FloatingPointError('Nonfinite local gradient norm')
        except (ValueError, FloatingPointError) as exc:
            error = exc
        # Every rank reaches this gate before either optimizer mutates state.
        if self._any_error(error):
            raise RuntimeError('Coordinated gradient preflight rejected; no optimizer started'
                               + (f': {error}' if error is not None else ': another rank failed'))
        config = torch.tensor([self.owned.lr, self.max_norm,
                               int(self.layout == 'sharded')], dtype=torch.float64,
                              device=self.device)
        smallest, largest = config.clone(), config.clone()
        dist.all_reduce(smallest, op=dist.ReduceOp.MIN, group=self.group)
        dist.all_reduce(largest, op=dist.ReduceOp.MAX, group=self.group)
        if not torch.equal(smallest, largest):
            raise RuntimeError('Rank optimizer settings differ; no optimizer started')
        total = torch.tensor(local_norm, dtype=torch.float64, device=self.device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.group)
        if not torch.isfinite(total) or float(total) < 0:
            raise RuntimeError('Global gradient norm is invalid; no optimizer started')
        norm = math.sqrt(float(total))
        scale = min(1., self.max_norm / (norm + 1e-6))
        core_applied, owned_applied, result, error = False, False, None, None
        try:
            for parameter in self.parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            self.core.step()
            core_applied = True
            result = self.owned.step(gradient_scale=scale)
            owned_applied = result['optimizer_step_applied'] is True
            if not owned_applied:
                raise RuntimeError('Owned row optimizer did not confirm an update')
        except Exception as exc:
            error = exc
        if self._any_error(error):
            raise RuntimeError('Coordinated optimizer step incomplete; partial updates possible; '
                               f'local core_applied={core_applied}, owned_applied={owned_applied}'
                               + (f': {error}' if error is not None else ': another rank failed'))
        self.step_count += 1
        return {**result, 'coordinated_step': self.step_count,
                'core_optimizer_step_applied': core_applied,
                'global_gradient_norm': norm, 'gradient_scale': scale,
                'core_layout': self.layout, 'core_gradients_reaveraged': False,
                'owned_gradients_reaveraged': False}

    def zero_grad(self):
        self.core.zero_grad(set_to_none=True)
        self.owned.zero_grad()
