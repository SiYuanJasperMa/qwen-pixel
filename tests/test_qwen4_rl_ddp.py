import torch

from qwen4_pixel.rl_ddp import ignored_cpu_lookup, preserve_cpu_table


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


def test_framework_can_register_frozen_lookup_as_buffer():
    model = torch.nn.Module()
    lookup = torch.nn.Module()
    lookup.register_buffer('weight', torch.zeros(8, 4))
    model.add_module('lookup', lookup)
    assert ignored_cpu_lookup(model, lookup) == ['lookup.weight']


def test_unrelated_cpu_parameter_is_rejected():
    import pytest
    model = torch.nn.Module()
    lookup = torch.nn.Embedding(8, 4)
    lookup.weight.requires_grad_(False)
    model.add_module('lookup', lookup)
    model.register_parameter('unrelated', torch.nn.Parameter(torch.ones(2)))
    with pytest.raises(ValueError, match='Unapproved CPU parameter'):
        ignored_cpu_lookup(model, lookup)
