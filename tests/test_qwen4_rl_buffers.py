from types import SimpleNamespace

import torch

from qwen4_pixel.rl_buffers import restore_rotary


class Rotary(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        values = torch.tensor([1., .3, .1], dtype=torch.float32)
        self.register_buffer('inv_freq', values.clone(), persistent=False)
        self.register_buffer('original_inv_freq', values.clone(), persistent=False)


def test_zero_materialized_buffers_are_reconstructed_without_changing_weights():
    model = torch.nn.Module()
    model.add_module('rotary', Rotary(SimpleNamespace()))
    model.register_parameter('weight', torch.nn.Parameter(torch.tensor([3., 4.])))
    before = model.weight.detach().clone()
    model.rotary.inv_freq.zero_()
    model.rotary.original_inv_freq = model.rotary.original_inv_freq.to(torch.bfloat16)
    records = restore_rotary(model, {Rotary})
    assert len(records) == 2
    assert not any(r['before_matches_source'] for r in records)
    assert model.rotary.inv_freq.dtype == torch.float32
    assert model.rotary.original_inv_freq.dtype == torch.float32
    assert torch.equal(model.rotary.inv_freq, torch.tensor([1., .3, .1]))
    assert torch.equal(model.weight, before)
    assert 'rotary.inv_freq' not in model.state_dict()


def test_correct_buffers_are_recorded_as_unchanged():
    model = torch.nn.Module()
    model.add_module('rotary', Rotary(SimpleNamespace()))
    records = restore_rotary(model, {Rotary})
    assert all(r['before_matches_source'] for r in records)
