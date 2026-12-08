"""Honor full-rank loading when the installed Qwen FSDP workaround defers peers."""


def install_full_rank_loading(qwen_module, config):
    if config.get('cpu_ram_efficient_loading') is not False:
        return False
    if config.get('fsdp_version') != 2:
        raise ValueError('This compatibility fix is only for native FSDP2')

    def load_every_rank(model_cls):
        if model_cls.__dict__.get('_swift_fsdp2_loading_patched', False):
            raise RuntimeError('Deferred checkpoint loader was installed before the RL plugin')
        # Keep the original Transformers from_pretrained methods. The installed
        # Swift workaround otherwise defers all peer checkpoint reads even when
        # cpu_ram_efficient_loading=False disables Accelerate's state broadcast.
        print('[QwenPixelRL] Independent pretrained checkpoint loading on every rank', flush=True)

    qwen_module._patch_qwen4_exp_fsdp2_loading = load_every_rank
    return True
