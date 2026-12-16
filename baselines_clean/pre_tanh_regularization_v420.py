"""Optional restoring gradient on learned continuous logits, before saturation."""
import math
import torch


def validate_pre_tanh_reg(value):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<0:
        raise ValueError('pre_tanh_reg must be finite and nonnegative')
    return float(value)


def masked_pre_tanh_penalty(logits,valid,learned,*,share_actor):
    keep=valid.unsqueeze(-1)&(learned>0)
    # Mask before squaring: unused fixed/dead logits cannot cause 0*inf.
    squared=torch.where(keep,logits,torch.zeros_like(logits)).square()
    per_sample=squared.sum(-1)/learned.sum().clamp_min(1.)
    counts=valid.to(torch.float32).sum(0)
    if share_actor:return per_sample.sum()/counts.sum().clamp_min(1.)
    return (per_sample.sum(0)/counts.clamp_min(1.)).sum()


@torch.no_grad()
def pre_tanh_xy_statistics(logits,squashed,valid):
    keep=valid.unsqueeze(-1)
    selected=torch.where(keep,logits[...,:2],torch.zeros_like(logits[...,:2]))
    denom=(2*valid.to(torch.float32).sum()).clamp_min(1.)
    return {'pre_tanh_xy_abs_mean':selected.abs().sum()/denom,
            'pre_tanh_xy_abs_max':selected.abs().amax(),
            'pre_tanh_xy_zero_grad_frac':((squashed[...,:2].abs()==1)&keep).float().sum()/denom}
