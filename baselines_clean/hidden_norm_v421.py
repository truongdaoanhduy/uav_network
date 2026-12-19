"""Opt-in FP32 hidden norms; no change to output Linear/Tanh or motion limits."""
from contextlib import contextmanager
import copy

import torch
from torch import nn

KINDS = ('none', 'batchnorm', 'layernorm', 'rmsnorm')


class MaskedBatchNorm1dV421(nn.BatchNorm1d):
    """BatchNorm with valid-sample moments and no statistics drift on empty data.

    Population variance normalizes this batch; the running variance uses the
    unbiased estimate, as in BatchNorm1d. Fewer than two valid rows use saved
    running statistics. Inference always uses saved statistics.
    """
    def __init__(self, features):
        super().__init__(features, eps=1e-5, momentum=.1)
        self.sample_mask = None

    def forward(self, x):
        if not self.training:return super().forward(x)
        if x.ndim != 2:raise ValueError('V421 BatchNorm requires (samples, features)')
        mask = (torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
                if self.sample_mask is None else self.sample_mask)
        if mask.shape != x.shape[:1]:raise ValueError('BatchNorm sample mask shape mismatch')
        valid = mask[:, None]
        count = mask.to(torch.float32).sum()
        mean = torch.where(valid, x, 0.).sum(0) / count.clamp_min(1)
        variance = torch.where(valid, (x-mean).square(), 0.).sum(0) / count.clamp_min(1)
        enough = count > 1
        # Own copies prevent autograd version conflicts when updating buffers.
        old_mean, old_var = self.running_mean.clone(), self.running_var.clone()
        chosen_mean = torch.where(enough, mean, old_mean)
        chosen_var = torch.where(enough, variance, old_var)
        with torch.no_grad():
            unbiased = variance.detach() * count / (count-1).clamp_min(1)
            self.running_mean.copy_(torch.where(enough,
                old_mean.lerp(mean.detach(), self.momentum), old_mean))
            self.running_var.copy_(torch.where(enough,
                old_var.lerp(unbiased, self.momentum), old_var))
            self.num_batches_tracked.add_(enough.to(torch.int64))
        return (x-chosen_mean) * torch.rsqrt(chosen_var+self.eps) * self.weight + self.bias


def normalized_copy(reference, kind):
    """Insert a norm between each hidden Linear and ReLU, retaining initial weights."""
    if kind not in KINDS:raise ValueError('Unknown hidden_norm: '+str(kind))
    result = copy.deepcopy(reference)
    if kind == 'none':return result
    layers = []
    old = list(result.net)
    for index, layer in enumerate(old):
        if isinstance(layer, nn.Linear) and index+1 < len(old) and isinstance(old[index+1], nn.ReLU):
            if kind == 'batchnorm':
                no_bias = nn.Linear(layer.in_features, layer.out_features, bias=False,
                                    device=layer.weight.device, dtype=layer.weight.dtype)
                with torch.no_grad():no_bias.weight.copy_(layer.weight)
                layers.append(no_bias)
                norm = MaskedBatchNorm1dV421(layer.out_features)
            else:
                layers.append(layer)
                if kind == 'layernorm':norm = nn.LayerNorm(layer.out_features, eps=1e-5)
                else:norm = nn.RMSNorm(layer.out_features, eps=1e-5)
            norm.to(device=layer.weight.device, dtype=torch.float32)
            layers.append(norm)
        else:
            layers.append(layer)
    result.net = nn.Sequential(*layers)
    return result


@contextmanager
def batchnorm_inference(module):
    norms = [m for m in module.modules() if isinstance(m, nn.BatchNorm1d)]
    previous = [m.training for m in norms]
    try:
        for m in norms:m.training = False
        yield
    finally:
        for m, mode in zip(norms, previous):m.training = mode


@contextmanager
def batchnorm_sample_mask(module, mask):
    norms = [m for m in module.modules() if isinstance(m, MaskedBatchNorm1dV421)]
    previous = [m.sample_mask for m in norms]
    try:
        for m in norms:m.sample_mask = mask
        yield
    finally:
        for m, old in zip(norms, previous):m.sample_mask = old


@torch.no_grad()
def copy_running_stats(source, target, active, tau=1.0):
    target_buffers = dict(target.named_buffers())
    rate = float(tau)
    for name, value in source.named_buffers():
        if 'running_' in name:
            saved = target_buffers[name]
            updated = value if rate >= 1.0 else saved.lerp(value, rate)
            saved.copy_(torch.where(active, updated, saved))
        elif 'num_batches_tracked' in name:
            saved = target_buffers[name]
            saved.copy_(torch.where(active, value, saved))
