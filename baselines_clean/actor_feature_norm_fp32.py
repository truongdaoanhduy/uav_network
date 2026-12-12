"""Optional unit-norm actor features, inspired by Björck et al. (ICLR 2022).

This controls hidden-feature scale; it does not bound the final weights or
biases and cannot guarantee an unsaturated policy for every task or seed.
The shared features feed both continuous and discrete heads in this hybrid
actor. The default actor architecture does not install this module.
"""
from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F


class UnitNormActorFeatures(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features, p=2, dim=-1, eps=1e-8)


def normalize_actor_features(mlp: nn.Module) -> None:
    """Insert before the final affine map, preserving every parameter key.

An explicit config/checkpoint guard is required because the state tensor
names intentionally remain compatible with the unnormalized architecture.
"""
    layers = list(mlp.net.named_children())
    mlp.net = nn.Sequential(OrderedDict(
        layers[:-1] + [("feature_norm", UnitNormActorFeatures())] + layers[-1:]))
