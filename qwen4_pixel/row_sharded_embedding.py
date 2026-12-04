"""Row-owned embedding lookup; the trainer must exclude it from DP sharding.

This component does not integrate the native model or load its checkpoint.
Use a separate communication group from a concurrent FSDP/ZeRO core trainer.
"""
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


def row_range(rows, world, rank):
    base, extra = divmod(rows, world)
    start = rank * base + min(rank, extra)
    return start, start + base + int(rank < extra)


def attach_row_shard(model, parameter_name, local_weight, group=None):
    """Replace an embedding leaf while preserving its native parameter name.

    The caller must exclude the returned module from the core DP/FSDP/ZeRO
    parameter management and must use a separate optimizer for its owned rows.
    This function does not load weights, run a forward, or build a trainer.
    """
    if not parameter_name.endswith('.weight'):
        raise ValueError('Bind the exact native embedding weight name')
    module_path = parameter_name.removesuffix('.weight')
    original = model.get_submodule(module_path)
    if not isinstance(original, nn.Embedding):
        raise ValueError('Only a native embedding leaf can be replaced')
    replacement = RowShardedEmbedding(original.num_embeddings, original.embedding_dim,
                                     local_weight, group=group)
    parent_path, leaf_name = module_path.rsplit('.', 1)
    setattr(model.get_submodule(parent_path), leaf_name, replacement)
    if model.get_parameter(parameter_name) is not replacement.weight:
        raise ValueError('Native embedding parameter name was not preserved')
    return replacement


class _ReturnEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, output_splits, input_splits, group):
        ctx.input_shape = value.shape
        ctx.output_splits, ctx.input_splits, ctx.group = output_splits, input_splits, group
        output = value.new_empty((sum(output_splits), *value.shape[1:]))
        dist.all_to_all_single(output, value.contiguous(),
                              output_split_sizes=output_splits,
                              input_split_sizes=input_splits, group=group)
        return output

    @staticmethod
    def backward(ctx, gradient):
        output = gradient.new_empty(ctx.input_shape)
        dist.all_to_all_single(output, gradient.contiguous(),
                              output_split_sizes=ctx.input_splits,
                              input_split_sizes=ctx.output_splits, group=ctx.group)
        return output, None, None, None


class RowShardedEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, local_weight, group=None,
                 average_gradient=True):
        super().__init__()
        if not dist.is_initialized():
            raise ValueError('Initialize a process group before constructing the component')
        self.group = group
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        if num_embeddings < 1 or embedding_dim < 1:
            raise ValueError('Embedding dimensions must be positive')
        self.start, self.end = row_range(num_embeddings, self.world, self.rank)
        if (tuple(local_weight.shape) != (self.end - self.start, embedding_dim)
                or not local_weight.is_contiguous() or not local_weight.is_floating_point()):
            raise ValueError('Provide the exact contiguous floating local row slice')
        self.weight = nn.Parameter(local_weight)
        self.average_gradient = average_gradient
        # Each owner receives derivatives from every requestor; DP averaging is
        # performed once here. Do not reduce this parameter again in the trainer.
        if average_gradient:
            self.weight.register_hook(lambda gradient: gradient / self.world)

    def forward(self, indices):
        invalid = indices.dtype != torch.long or indices.device != self.weight.device
        if not invalid:
            invalid = bool(((indices < 0) | (indices >= self.num_embeddings)).any())
        flag = torch.tensor(int(invalid), dtype=torch.int32, device=self.weight.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
        if flag.item():
            raise IndexError('At least one rank has an invalid embedding index or device')
        flat = indices.reshape(-1)
        boundaries = torch.tensor([row_range(self.num_embeddings, self.world, rank)[0]
                                   for rank in range(1, self.world)], device=flat.device)
        owners = torch.bucketize(flat, boundaries, right=True)
        order = torch.argsort(owners, stable=True)
        send_counts = torch.bincount(owners, minlength=self.world).to(torch.long)
        receive_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(receive_counts, send_counts, group=self.group)
        outgoing, incoming = send_counts.tolist(), receive_counts.tolist()
        requested = torch.empty(sum(incoming), dtype=torch.long, device=flat.device)
        dist.all_to_all_single(requested, flat[order].contiguous(),
                              output_split_sizes=incoming, input_split_sizes=outgoing,
                              group=self.group)
        values = F.embedding(requested - self.start, self.weight)
        returned = _ReturnEmbedding.apply(values, outgoing, incoming, self.group)
        inverse = torch.argsort(order)
        return returned[inverse].reshape(*indices.shape, self.embedding_dim)

    @torch.no_grad()
    def gather_full_weight_cpu(self, export_group=None, chunk_rows=131072):
        """Reassemble on rank zero using bounded CPU chunks, not GPU gathers."""
        if chunk_rows < 1:
            raise ValueError('CPU export chunk size must be positive')
        comm = self.group if self.group is not None else dist.group.WORLD
        export = export_group if export_group is not None else dist.group.WORLD
        if (dist.get_process_group_ranks(comm) != dist.get_process_group_ranks(export)
                or dist.get_backend(export) != 'gloo'):
            raise ValueError('CPU export needs a Gloo group with the same ordered ranks')
        full = torch.empty((self.num_embeddings, self.embedding_dim), dtype=self.weight.dtype,
                           device='cpu') if self.rank == 0 else None
        max_rows = row_range(self.num_embeddings, self.world, 0)[1]
        destination = dist.get_process_group_ranks(export)[0]
        for offset in range(0, max_rows, chunk_rows):
            width = min(chunk_rows, max_rows - offset)
            chunk = torch.zeros((width, self.embedding_dim), dtype=self.weight.dtype)
            available = max(0, min(width, self.end - self.start - offset))
            if available:
                chunk[:available].copy_(self.weight[offset:offset + available].detach().cpu())
            gathered = [torch.empty_like(chunk) for _ in range(self.world)] if self.rank == 0 else None
            dist.gather(chunk, gather_list=gathered, dst=destination, group=export)
            if self.rank == 0:
                for rank, value in enumerate(gathered):
                    start, end = row_range(self.num_embeddings, self.world, rank)
                    count = max(0, min(width, end - start - offset))
                    if count:
                        full[start + offset:start + offset + count].copy_(value[:count])
        return full
