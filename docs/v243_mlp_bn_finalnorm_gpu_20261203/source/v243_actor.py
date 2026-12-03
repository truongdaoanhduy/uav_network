"""Exact V243 ACTOR comparison: NO residual/skip blocks.

Observation553 -> Linear(553,256) -> BN(256) -> ReLU
               -> Linear(256,256) -> BN(256) -> ReLU
               -> {LayerNorm | RMSNorm | BatchNorm}(256)
               -> Linear(256,2) -> PRE-TANH LOGITS

MATD3's existing act_batch/update applies torch.tanh() OUTSIDE this module.
The three variants differ ONLY in final normalization.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class V243BNMLPActor(nn.Module):
    def __init__(self, final_norm: str, *, obs_dim: int = 553,
                 hidden_dim: int = 256, action_dim: int = 2):
        super().__init__()
        if final_norm not in ("ln", "rms", "bn"):
            raise ValueError("final_norm must be one of: ln, rms, bn")
        if (obs_dim, hidden_dim, action_dim) != (553, 256, 2):
            raise ValueError("Frozen V157 shape contract is (553, 256, 2)")
        self.final_norm_name = final_norm
        self.linear1 = nn.Linear(obs_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim, eps=1e-6, momentum=0.01)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim, eps=1e-6, momentum=0.01)
        if final_norm == "ln":
            self.final_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        elif final_norm == "rms":
            self.final_norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        else:
            self.final_norm = nn.BatchNorm1d(hidden_dim, eps=1e-6, momentum=0.01)
        self.linear_out = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.linear1(obs)))
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.final_norm(x)
        return self.linear_out(x)  # raw logits; old MATD3 applies torch.tanh

    def action(self, obs: torch.Tensor) -> torch.Tensor:
        """For unit tests ONLY; the frozen learner already applies tanh."""
        return torch.tanh(self.forward(obs))
