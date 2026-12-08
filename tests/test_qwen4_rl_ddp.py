import torch

from qwen4_pixel.rl_ddp import ignored_cpu_lookup, lookup_module, preserve_cpu_table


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


def test_swift_hidden_proxy_is_found_through_adapter_wrapper():
    class HostProxy(torch.nn.Module):
        def __init__(self, embedding):
            super().__init__()
            object.__setattr__(self, '_host_embedding', embedding)

        @property
        def weight(self):
            return self._host_embedding.weight

    proxy = HostProxy(torch.nn.Embedding(8, 4))
    nested = torch.nn.Module()
    nested.add_module('ple_embedding', torch.nn.Module())
    nested.ple_embedding.add_module('ngram_embedding', proxy)
    wrapper = torch.nn.Module()
    wrapper.add_module('base_model', nested)
    assert lookup_module(wrapper) is proxy
    before = proxy.weight.detach().clone()
    preserve_cpu_table(proxy)
    wrapper.to(dtype=torch.float64)
    assert proxy.weight.dtype == torch.float32
    assert not proxy.weight.requires_grad
    assert torch.equal(proxy.weight, before)
    assert ignored_cpu_lookup(wrapper, proxy) == []


def test_multiple_distinct_ple_tables_are_rejected():
    import pytest
    model = torch.nn.Module()
    for name in ('first', 'second'):
        layer = torch.nn.Module()
        layer.add_module('ple_embedding', torch.nn.Module())
        layer.ple_embedding.add_module('ngram_embedding', torch.nn.Embedding(8, 4))
        model.add_module(name, layer)
    with pytest.raises(ValueError, match='Exactly one PLE lookup'):
        lookup_module(model)
