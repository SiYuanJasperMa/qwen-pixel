import pytest
import torch

from qwen4_pixel.rl_optimizer import install_state_offload, state_summary


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_adamw_updates_and_state_match_standard_optimizer(device):
    value = torch.arange(32, dtype=torch.float32, device=device).reshape(8, 4) / 32
    expected = torch.nn.Parameter(value.clone())
    actual = torch.nn.Parameter(value.clone())
    reference = torch.optim.AdamW([expected], lr=1e-3)
    offloaded = torch.optim.AdamW([actual], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(offloaded, lambda step: 1.)
    install_state_offload(offloaded)
    for step in range(3):
        gradient = torch.full_like(value, .1 + step * .2)
        expected.grad = gradient.clone()
        actual.grad = gradient.clone()
        reference.step()
        offloaded.step()
        scheduler.step()
        assert torch.equal(expected, actual)
        assert state_summary(offloaded)['all_moments_on_cpu']
        for key, tensor in reference.state[expected].items():
            assert torch.equal(tensor.cpu(), offloaded.state[actual][key].cpu())
    assert state_summary(offloaded)['moment_bytes'] == 2 * value.numel() * value.element_size()


def test_state_returns_to_cpu_on_step_error():
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([parameter])
    optimizer.state[parameter]['exp_avg'] = torch.zeros(4)

    def fail(*args, **kwargs):
        raise RuntimeError('optimizer failure')

    optimizer.step = fail
    install_state_offload(optimizer)
    with pytest.raises(RuntimeError, match='optimizer failure'):
        optimizer.step()
    assert state_summary(optimizer)['all_moments_on_cpu']
