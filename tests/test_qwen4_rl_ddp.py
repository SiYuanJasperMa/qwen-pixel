import torch

from qwen4_pixel.rl_ddp import preserve_cpu_table


def test_parent_conversion_leaves_frozen_lookup_unchanged():
    model = torch.nn.Module()
    model.add_module('lookup', torch.nn.Embedding(8, 4))
    model.add_module('linear', torch.nn.Linear(4, 2))
    before = model.lookup.weight.detach().clone()
    preserve_cpu_table(model.lookup)
    model.to(dtype=torch.float64)
    assert model.lookup.weight.dtype == torch.float32
    assert model.lookup.weight.device.type == 'cpu'
    assert not model.lookup.weight.requires_grad
    assert torch.equal(model.lookup.weight, before)
    assert model.linear.weight.dtype == torch.float64
