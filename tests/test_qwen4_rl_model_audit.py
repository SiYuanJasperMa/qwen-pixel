import torch

from qwen4_pixel.rl_model_audit import source_key, source_slice


def test_activation_checkpoint_wrapper_names_match_source_keys():
    source = 'base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight'
    for adapter in ('default', 'ref_adapter'):
        live = ('base_model.model.model.visual.blocks.0._checkpoint_wrapped_module.'
                f'attn.qkv.lora_B.{adapter}.weight')
        assert source_key(live) == source


class Shard:
    dim = 0

    def is_shard(self):
        return True


class Mesh:
    def __init__(self, rank, count):
        self.rank, self.count = rank, count

    def get_local_rank(self):
        return self.rank

    def size(self):
        return self.count


class Parameter:
    placements = (Shard(),)

    def __init__(self, local, shape, rank, count):
        self.local, self.shape = local, shape
        self.device_mesh = Mesh(rank, count)

    def to_local(self):
        return self.local


def test_source_rows_follow_rank_and_dtype():
    source = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    for rank in range(4):
        local = source[rank * 3:(rank + 1) * 3].to(torch.bfloat16)
        parameter = Parameter(local, source.shape, rank, 4)
        actual, expected = source_slice(parameter, source, limit=5)
        assert torch.equal(actual, expected)
        assert actual.numel() == min(local.numel(), 5)


def test_wrong_rank_or_modified_weights_do_not_match():
    source = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    parameter = Parameter(source[:3], source.shape, 1, 4)
    actual, expected = source_slice(parameter, source)
    assert not torch.equal(actual, expected)


def test_empty_shard_and_replicated_parameter():
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    parameter = Parameter(source[:0], source.shape, 7, 8)
    actual, expected = source_slice(parameter, source)
    assert actual.numel() == expected.numel() == 0
    actual, expected = source_slice(source, source, limit=4)
    assert torch.equal(actual, expected)


def test_expert_tensor_reads_only_contiguous_prefix():
    source = torch.arange(8 * 4 * 64, dtype=torch.float32).reshape(8, 4, 64)
    parameter = Parameter(source[2:4], source.shape, 1, 4)
    actual, expected = source_slice(parameter, source, limit=100)
    assert actual.numel() == 100
    assert torch.equal(actual, expected)
