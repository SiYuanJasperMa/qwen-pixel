"""Full-parameter assistant token probabilities without allocating full logits."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def materialize_meta_on_cpu(model):
    """Use uninitialized CPU storage before FSDP wraps nested modules.

    FSDP checks devices before its meta initializer. Once an inner wrapper has
    materialized CUDA tensors, an outer CUDA/meta mixture is rejected. CPU/CUDA
    is supported with device_id; rank-zero state broadcast fills these tensors.
    Preserve parameter aliases and avoid full FP32 allocation on each GPU.
    """
    replacements = {}
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is not None and param.is_meta:
                if id(param) not in replacements:
                    replacements[id(param)] = torch.nn.Parameter(
                        torch.empty_like(param, device='cpu'), requires_grad=param.requires_grad)
                module._parameters[name] = replacements[id(param)]
        for name, buffer in list(module._buffers.items()):
            if buffer is not None and buffer.is_meta:
                if id(buffer) not in replacements:
                    replacements[id(buffer)] = torch.empty_like(buffer, device='cpu')
                module._buffers[name] = replacements[id(buffer)]
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError('Registered meta tensors remain before FSDP wrapping')
    return model


class TokenLogprobHead(torch.nn.Module):
    def __init__(self, head, chunk_size=128):
        super().__init__()
        if head.bias is not None:
            raise ValueError('Expected a bias-free native LM head')
        self.weight=head.weight;self.chunk_size=chunk_size

    def forward(self,hidden,labels,temperature=.8):
        targets=labels[:,1:].reshape(-1)
        positions=targets.ne(-100)
        hidden=hidden[:,:-1,:].reshape(-1,hidden.shape[-1])[positions]
        targets=targets[positions]
        if targets.numel()==0 or temperature<=0:
            raise ValueError('Missing sampled assistant tokens or invalid temperature')
        def part(x,weight,y):
            return -F.cross_entropy(F.linear(x,weight).float()/temperature,y,reduction='none')
        values=[]
        for i in range(0,targets.numel(),self.chunk_size):
            args=(hidden[i:i+self.chunk_size],self.weight,targets[i:i+self.chunk_size])
            values.append(checkpoint(part,*args,use_reentrant=False) if torch.is_grad_enabled() else part(*args))
        return torch.cat(values)


class FullGRPOModel(torch.nn.Module):
    def __init__(self,native,chunk_size=128):
        super().__init__();self.model=native.model
        self.lm_head=TokenLogprobHead(native.lm_head,chunk_size)
    def forward(self,labels,temperature=.8,**batch):
        outputs=self.model(**batch,use_cache=False,return_dict=True)
        return self.lm_head(outputs.last_hidden_state,labels,temperature)


def grpo_loss(current,old,reference,advantage,beta=.01,clip=.2):
    if current.shape!=old.shape or current.shape!=reference.shape or not current.numel():
        raise ValueError('Sampled token probability shapes disagree')
    if not all(bool(torch.isfinite(v).all()) for v in (current,old,reference)):
        raise ValueError('Nonfinite sampled probabilities')
    log_ratio=current-old
    if float(log_ratio.detach().abs().max())>20:
        raise ValueError('Policy probability mismatch is too large; inspect synchronization')
    ratio=log_ratio.exp()
    surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage)
    delta=(reference-current).clamp(-20,20)
    kl=delta.exp()-delta-1
    loss=(-surrogate+beta*kl).mean()
    return loss,{'mean_token_kl':float(kl.detach().mean()),
        'clipped_token_fraction':float(((ratio.detach()<1-clip)|(ratio.detach()>1+clip)).float().mean()),
        'mean_abs_old_logprob_difference':float(log_ratio.detach().abs().mean()),
        'sampled_tokens':current.numel()}
