"""Native DDP LoRA preparation while preserving the frozen CPU PLE table."""
import os
from types import MethodType


def preserve_cpu_table(embedding):
    if embedding.weight.device.type != 'cpu':
        raise ValueError('The frozen PLE lookup must already be on CPU')
    embedding.weight.requires_grad_(False)

    def preserve_cpu(self, fn, recurse=True):
        return self

    embedding._apply = MethodType(preserve_cpu, embedding)


def ignored_cpu_lookup(model, embedding):
    allowed = {id(embedding.weight)}
    allowed.update(id(p) for p in embedding.parameters())
    allowed.update(id(b) for b in embedding.buffers())
    ignored = []
    for name, parameter in model.named_parameters():
        if parameter.device.type != 'cpu':
            continue
        if id(parameter) not in allowed or parameter.requires_grad:
            raise ValueError('Unapproved CPU parameter in DDP: ' + name)
        ignored.append(name)
    for name, buffer in model.named_buffers():
        if buffer.device.type == 'cpu' and id(buffer) in allowed:
            ignored.append(name)
    return ignored


def install():
    import swift.model.models.qwen as qwen
    from swift.pipelines.train.rlhf import SwiftRLHF

    original_load = qwen.Qwen4ExpLoader.get_model

    def load(self, model_dir, config, processor, model_kwargs):
        options = dict(model_kwargs, device_map='cuda:' + os.environ['LOCAL_RANK'])
        model = original_load(self, model_dir, config, processor, options)
        embedding = qwen._qwen4_exp_single_ngram_module(model)
        if embedding is None or embedding.weight.device.type != 'cpu':
            raise ValueError('DDP requires the frozen PLE table to remain on CPU')
        preserve_cpu_table(embedding)
        return model

    qwen.Qwen4ExpLoader.get_model = load
    original_prepare = SwiftRLHF.prepare_model.__func__

    def prepare(cls, args, model, **kwargs):
        model = original_prepare(cls, args, model, **kwargs)
        embedding = qwen._qwen4_exp_single_ngram_module(model)
        if embedding is None or embedding.weight.device.type != 'cpu' or embedding.weight.requires_grad:
            raise ValueError('The CPU PLE lookup must be frozen')
        ignored = ignored_cpu_lookup(model, embedding)
        model._ddp_params_and_buffers_to_ignore = ignored
        return model

    SwiftRLHF.prepare_model = classmethod(prepare)
