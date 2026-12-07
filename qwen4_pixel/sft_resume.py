"""Recreate PEFT structure before Accelerate restores native FSDP2 tensors.

Swift's FSDP2 save path stores tensors with DCP rather than adapter_config.json.
Its generic adapter loader consequently returns an empty SwiftModel on resume.
Use Swift's supported model-prepare hook to restore the original PEFT structure;
Accelerate remains responsible for model, optimizer, scheduler and RNG loading.
"""
import json
from pathlib import Path


def restore_fsdp_adapter_structure(args, model):
    checkpoint = getattr(args, 'resume_from_checkpoint', None)
    if not checkpoint or args.tuner_type != 'lora' or args.model_type != 'qwen4_moe':
        return model
    checkpoint = Path(checkpoint)
    if not (checkpoint / 'pytorch_model_fsdp_0/.metadata').is_file():
        return model
    from swift.tuners.base import SwiftModel
    if not isinstance(model, SwiftModel) or model.adapters:
        return model
    from swift.pipelines.train.tuner import prepare_adapter
    from qwen4_pixel.adapter_scope import adapter_scope
    from qwen4_pixel.io import sha, write
    marker = json.loads((checkpoint / 'qwen_pixel_ready.json').read_text())
    prior = json.loads((checkpoint.parent / 'trainability_receipt.json').read_text())
    if (marker['rank'] != args.lora_rank or marker['alpha'] != args.lora_alpha
            or marker['trainer_state_sha256'] != sha(checkpoint / 'trainer_state.json')
            or marker['model_metadata_sha256'] != sha(checkpoint / 'pytorch_model_fsdp_0/.metadata')):
        raise ValueError('FSDP resume checkpoint identity or LoRA configuration changed')
    base = model.base_model
    base.requires_grad_(False)
    restored = prepare_adapter(args, base)
    scope = adapter_scope(restored, args.lora_rank, args.lora_alpha)
    if (scope['trainable_parameter_elements'] != prior['trainable_parameter_elements']
            or scope['trainable_groups'] != prior['trainable_groups']):
        raise ValueError('Recreated resume adapters differ from the saved checkpoint scope')
    if int(getattr(args, 'local_rank', -1)) == 0:
        write(Path(args.output_dir) / 'resume_structure_receipt.json', {
            'checkpoint': str(checkpoint), 'saved_step': marker['step'],
            'model_loading': 'Accelerate native DCP; optimizer/scheduler/RNG unchanged',
            'empty_swift_wrapper_replaced': True, **scope})
    return restored
