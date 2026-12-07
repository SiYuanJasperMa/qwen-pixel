"""Audit the main LoRA scope and publish durable checkpoint readiness markers."""
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import sha, write
from qwen4_pixel.adapter_scope import adapter_scope
from swift.callbacks import callbacks_map
from swift.callbacks.base import TrainerCallback
from swift.tuner_plugin import model_prepare_hooks
from qwen4_pixel.sft_resume import restore_fsdp_adapter_structure

model_prepare_hooks['qwen_pixel_fsdp_resume'] = restore_fsdp_adapter_structure


class MainCheckpointCallback(TrainerCallback):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.plan = json.loads(Path(os.environ['QWEN_PIXEL_MAIN_PLAN']).read_text())
        self.phase = os.environ['QWEN_PIXEL_MAIN_PHASE']
        self.data_hash = self.plan['training_data_sha256'] if self.phase == 'main' else self.plan['probe_sha256']

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        import torch
        scope = adapter_scope(model, self.plan['rank'], self.plan['alpha'])
        if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '0')) != 8:
            raise ValueError('The main experiment requires eight active CUDA ranks')
        if self.phase == 'main' and state.max_steps != self.plan['expected_steps']:
            raise ValueError('The main experiment must consume the planned two epochs')
        if state.is_world_process_zero:
            write(Path(args.output_dir) / 'trainability_receipt.json',
                  scope | {'phase': self.phase, 'at': time.time(), 'world_size': 8,
                           'device': torch.cuda.get_device_name(), 'planned_steps': state.max_steps,
                           'source_only': True, 'data_sha256': self.data_hash,
                           'code_commit': CODE.name})

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        import torch.distributed as dist
        if dist.is_initialized():
            dist.barrier()
        if state.is_world_process_zero:
            checkpoint = Path(args.output_dir) / f'checkpoint-{state.global_step}'
            required = [checkpoint / 'pytorch_model_fsdp_0/.metadata',
                        checkpoint / 'optimizer_0/.metadata', checkpoint / 'trainer_state.json',
                        checkpoint / 'scheduler.pt']
            required += [checkpoint / f'rng_state_{rank}.pth' for rank in range(8)]
            if not all(f.is_file() and f.stat().st_size for f in required):
                raise ValueError('Checkpoint lacks model, optimizer or scheduler state')
            saved = json.loads((checkpoint / 'trainer_state.json').read_text())
            if saved['global_step'] != state.global_step:
                raise ValueError('Checkpoint step readback mismatch')
            marker = {'step': state.global_step, 'epoch': state.epoch,
                      'checkpoint': str(checkpoint), 'run': self.plan['run'],
                      'rank': self.plan['rank'], 'alpha': self.plan['alpha'],
                      'phase': self.phase, 'data_sha256': self.data_hash,
                      'model_revision': self.plan['model_revision'], 'code_commit': CODE.name,
                      'trainer_state_sha256': sha(checkpoint / 'trainer_state.json'),
                      'model_metadata_sha256': sha(checkpoint / 'pytorch_model_fsdp_0/.metadata'),
                      'ready': True, 'at': time.time()}
            if self.phase == 'main':
                write(Path(self.plan['marker_directory']) / f'step-{state.global_step:05d}.json', marker)
            write(checkpoint / 'qwen_pixel_ready.json', marker)
        if dist.is_initialized():
            dist.barrier()
        return control


callbacks_map['qwen_pixel_main'] = MainCheckpointCallback
