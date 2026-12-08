"""Native ms-swift GRPO reward plugin; only complete CPU outcomes become rewards."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import write
from swift.rewards import ORM, orms
from swift.callbacks import callbacks_map
from swift.callbacks.base import TrainerCallback

if os.environ.get('QWEN_PIXEL_RL_PLAN'):
    import swift.model.models.qwen as qwen_loader
    from qwen4_pixel.rl_loading import install_full_rank_loading
    startup_plan = json.loads(Path(os.environ['QWEN_PIXEL_RL_PLAN']).read_text())
    install_full_rank_loading(qwen_loader, startup_plan.get('fsdp_config', {}))


class PixelOutcomeReward(ORM):
    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self.plan = json.loads(Path(os.environ['QWEN_PIXEL_RL_PLAN']).read_text())
        self.root = Path(self.plan['queue'])
        self.sequence = 0

    def __call__(self, completions, solution, trainer_state=None, **kwargs):
        values = []
        for index, (completion, encoded) in enumerate(zip(completions, solution)):
            if not isinstance(completion, str):
                raise ValueError('Unexpected completion representation; reward is unknown')
            task = json.loads(encoded)
            request = {'run_id': self.plan['run_name'], 'rank': int(os.environ.get('RANK', '0')),
                       'step': trainer_state.global_step, 'sequence': self.sequence,
                       'sample': index, 'task': task, 'completion': completion}
            self.sequence += 1
            key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            request['key'] = key
            path = self.root / 'requests' / (key + '.json')
            if not path.exists():
                write(path, request)
            started = time.monotonic()
            response = self.root / 'responses' / (key + '.json')
            while True:
                if response.is_file():
                    result = json.loads(response.read_text())
                    if result.get('key') != key:
                        raise ValueError('Reward response identity differs')
                    reward = result.get('reward')
                    if reward is not None:
                        if type(reward) not in (int, float) or not 0 <= reward <= 1:
                            raise ValueError('Invalid complete reward')
                        values.append(float(reward))
                        break
                if time.monotonic() - started > 7200:
                    raise RuntimeError('CPU reward still pending; no zero reward substituted')
                time.sleep(2)
        return values


class PixelRLCallback(TrainerCallback):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.plan = json.loads(Path(os.environ['QWEN_PIXEL_RL_PLAN']).read_text())
        self.output = Path(self.plan['output'])
        self.before = {}
        self.reference = {}
        self.update_verified = False

    @staticmethod
    def sample(parameter):
        value = parameter.to_local() if hasattr(parameter, 'to_local') else parameter
        return value.detach().float().flatten()[:128].cpu().clone()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        import torch
        parameters = dict(model.named_parameters())
        trainable = {n: p for n, p in parameters.items() if p.requires_grad}
        reference = {n: p for n, p in parameters.items() if '.ref_adapter.' in n}
        if (int(os.environ.get('WORLD_SIZE', '0')) != 8 or state.max_steps != 100
                or not trainable or any('lora_' not in n for n in trainable)
                or not reference or any(p.requires_grad for p in reference.values())):
            raise ValueError('Eight-rank LoRA policy and frozen SFT reference required')
        from qwen4_pixel.rl_model_audit import audit
        loaded = audit(model, self.plan)
        write(self.output / ('source_tensor_audit_rank' + os.environ['RANK'] + '.json'), loaded)
        if not loaded['all_sampled_tensors_match']:
            raise ValueError('Live base/policy/reference tensors differ from source files')
        eligible = [n for n in trainable if '.lora_B.' in n]
        vision = [n for n in eligible if 'visual' in n or 'vision' in n][:4]
        language = [n for n in eligible if n not in vision and 'visual' not in n and 'vision' not in n][:4]
        chosen = vision + language
        self.before = {n: self.sample(parameters[n]) for n in chosen}
        self.reference = {n: self.sample(p) for n, p in list(reference.items())[:8]}
        write(self.output / ('model_ready_rank' + os.environ['RANK'] + '.json'), {
            'source_step': 4500, 'method': 'qwen4_lora_grpo', 'world_size': 8,
            'policy_trainable_parameters': sum(p.numel() for p in trainable.values()),
            'reference_adapter_frozen': True, 'device': torch.cuda.get_device_name(),
            'planned_optimizer_steps': 100, 'sampling_backend': 'transformers', 'ready_at': time.time()})

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.update_verified:
            return
        import torch
        import torch.distributed as dist
        parameters = dict(model.named_parameters())
        delta = sum(float((self.sample(parameters[n]) - old).abs().sum()) for n, old in self.before.items())
        stable = all(torch.equal(self.sample(parameters[n]), old) for n, old in self.reference.items())
        value = torch.tensor([delta, float(stable)], device=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
        dist.all_reduce(value)
        proof = {'optimizer_step': state.global_step, 'policy_delta_l1': float(value[0]),
                 'sampled_reference_unchanged': int(value[1]) == 8, 'recorded_at': time.time()}
        if int(os.environ['RANK']) == 0:
            write(self.output / ('update_probe_step' + str(state.global_step) + '.json'), proof)
            if value[0] > 0 and int(value[1]) == 8:
                write(self.output / 'first_update.json', proof)
        if int(value[1]) != 8:
            raise RuntimeError('Frozen reference changed')
        # Warmup can make the first optimizer step use LR=0. A step counter
        # without a measured policy change remains unverified, not a failure.
        self.update_verified = bool(value[0] > 0)


orms['qwen_pixel_outcome'] = PixelOutcomeReward
callbacks_map['qwen_pixel_rl'] = PixelRLCallback
