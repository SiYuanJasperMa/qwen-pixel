"""Chunked FP32 CPU AdamW for an owned embedding row slice.

The trainer must exclude this parameter from its core FSDP/ZeRO optimizer.
RowShardedEmbedding already averages its gradient; this optimizer does no
collectives and must not divide the gradient by the world size again. Global
gradient clipping and coordinated failure handling belong to the trainer.
This component does not launch SFT or save a full model checkpoint.
"""
import math

import torch


class RowShardCPUAdamW:
    def __init__(self, parameter, *, lr=1e-5, betas=(.9, .999), eps=1e-8,
                 weight_decay=.01, chunk_elements=1_048_576):
        if (not isinstance(parameter, torch.nn.Parameter)
                or not parameter.requires_grad or parameter.ndim != 2
                or not parameter.is_contiguous()
                or parameter.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
            raise ValueError('Provide the trainable contiguous owned row parameter')
        if (not math.isfinite(lr) or lr < 0 or not math.isfinite(eps) or eps <= 0
                or not math.isfinite(weight_decay) or weight_decay < 0
                or len(betas) != 2 or any(not 0 <= b < 1 for b in betas)
                or not isinstance(chunk_elements, int) or isinstance(chunk_elements, bool)
                or chunk_elements < 1):
            raise ValueError('Invalid AdamW settings or CPU staging chunk size')
        self.parameter = parameter
        self.lr, self.betas, self.eps = lr, tuple(betas), eps
        self.weight_decay, self.chunk_elements = weight_decay, chunk_elements
        self.master = parameter.detach().to(device='cpu', dtype=torch.float32, copy=True)
        self.exp_avg = torch.zeros_like(self.master)
        self.exp_avg_sq = torch.zeros_like(self.master)
        self.step_count = 0

    def _gradient(self):
        gradient = self.parameter.grad
        if gradient is None:
            raise ValueError('Missing row gradient is not a verified zero gradient')
        if gradient.is_sparse or gradient.shape != self.parameter.shape:
            raise ValueError('The owned row optimizer requires its dense gradient')
        return gradient.detach().reshape(-1)

    def _chunks(self, gradient):
        for start in range(0, gradient.numel(), self.chunk_elements):
            end = min(start + self.chunk_elements, gradient.numel())
            yield start, end, gradient[start:end].to(device='cpu', dtype=torch.float32)

    @torch.no_grad()
    def gradient_norm_squared(self):
        """Return this owner's contribution, without reducing or averaging it."""
        total = 0.
        for _, _, value in self._chunks(self._gradient()):
            if not torch.isfinite(value).all():
                raise FloatingPointError('Nonfinite owned row gradient')
            total += float(value.double().square().sum())
        return total

    @torch.no_grad()
    def step(self, *, gradient_scale=1.):
        if not math.isfinite(gradient_scale) or not 0 <= gradient_scale <= 1:
            raise ValueError('Pass the trainer verified global clipping factor in [0, 1]')
        if not math.isfinite(self.lr) or self.lr < 0:
            raise ValueError('Invalid scheduled learning rate')
        gradient = self._gradient()
        # Validate all chunks before mutating any parameter or optimizer state.
        # Across ranks the trainer must coordinate this preflight before any
        # rank commits its step; local failure handling alone is insufficient.
        self.gradient_norm_squared()
        master = self.master.reshape(-1)
        momentum, variance = self.exp_avg.reshape(-1), self.exp_avg_sq.reshape(-1)
        weight = self.parameter.reshape(-1)
        next_step = self.step_count + 1
        beta1, beta2 = self.betas
        bias1, bias2 = 1 - beta1 ** next_step, 1 - beta2 ** next_step
        delta = 0.
        for start, end, value in self._chunks(gradient):
            value = value * gradient_scale
            current, first, second = master[start:end], momentum[start:end], variance[start:end]
            previous = current.clone()
            current.mul_(1 - self.lr * self.weight_decay)
            first.lerp_(value, 1 - beta1)
            second.mul_(beta2).addcmul_(value, value, value=1 - beta2)
            denominator = second.sqrt().div_(math.sqrt(bias2)).add_(self.eps)
            current.addcdiv_(first, denominator, value=-self.lr / bias1)
            weight[start:end].copy_(current)
            delta += float((current - previous).double().abs().sum())
        self.step_count = next_step
        return {'optimizer_step_applied': True, 'step': next_step,
                'owned_master_delta_l1': delta, 'master_dtype': 'float32',
                'master_device': 'cpu', 'gradient_scale': gradient_scale}

    def zero_grad(self):
        self.parameter.grad = None
