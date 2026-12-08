from types import SimpleNamespace

import pytest

from qwen4_pixel.rl_loading import install_full_rank_loading


def test_full_rank_loading_keeps_original_model_methods():
    original = object()
    module = SimpleNamespace(_patch_qwen4_exp_fsdp2_loading=original)
    config = {'fsdp_version': 2, 'cpu_ram_efficient_loading': False}
    assert install_full_rank_loading(module, config)

    class Model:
        _load_pretrained_model = object()

    load = Model._load_pretrained_model
    module._patch_qwen4_exp_fsdp2_loading(Model)
    assert Model._load_pretrained_model is load
    assert '_swift_fsdp2_loading_patched' not in Model.__dict__


def test_efficient_loading_retains_the_installed_loader():
    original = object()
    module = SimpleNamespace(_patch_qwen4_exp_fsdp2_loading=original)
    assert not install_full_rank_loading(module, {'cpu_ram_efficient_loading': True})
    assert module._patch_qwen4_exp_fsdp2_loading is original


def test_already_deferred_model_is_rejected():
    module = SimpleNamespace()
    install_full_rank_loading(module, {'fsdp_version': 2, 'cpu_ram_efficient_loading': False})

    class Model:
        _swift_fsdp2_loading_patched = True

    with pytest.raises(RuntimeError, match='before the RL plugin'):
        module._patch_qwen4_exp_fsdp2_loading(Model)
