"""Inspect which parameters the LoRA optimizer may update, without running a model."""


def adapter_scope(model, rank, alpha):
    config = getattr(model, 'peft_config', None)
    if not config or any(c.r != rank or c.lora_alpha != alpha for c in config.values()):
        raise ValueError('Runtime LoRA rank/alpha differs from the main experiment')
    groups = {'language': 0, 'vision': 0, 'aligner': 0}
    total, trainable = 0, 0
    for name, parameter in model.named_parameters():
        total += parameter.numel()
        if not parameter.requires_grad:
            continue
        if 'lora_' not in name:
            raise ValueError('Unexpected trainable base parameter: ' + name)
        trainable += parameter.numel()
        group = 'aligner' if 'merger' in name or 'aligner' in name else (
            'vision' if 'visual' in name or 'vision' in name else 'language')
        groups[group] += parameter.numel()
    if not trainable or not groups['language'] or not groups['vision'] or not groups['aligner']:
        raise ValueError('Language, vision and aligner adapters must all be trainable')
    return {'total_parameter_elements': total, 'trainable_parameter_elements': trainable,
            'trainable_groups': groups, 'all_trainable_parameters_are_adapters': True,
            'lora_rank': rank, 'lora_alpha': alpha}
