"""V255 opt-in MATD3: Linear-BatchNorm-ReLU x2, then Linear-Tanh.

Six independent deterministic actors; unchanged canonical twin critics and TD3
updates. Training-mode BN is used ONLY for delayed actor gradient updates;
rollout, evaluation, and target actors use saved running statistics.
"""
from copy import deepcopy

import torch
from torch import nn

from .canonical_continuous import CanonicalContinuousMATD3
from .matd3_actor_bn import MATD3ActorBN


class MATD3ActorHiddenBN(MATD3ActorBN):
    """Two hidden BatchNorm1d layers; no output BN, scale, or critic BN."""

    checkpoint_format = "v255_matd3_actor_hidden_bn_v1"

    def __init__(self, config, observation_dim, state_dim, device="cpu"):
        # Deliberately skip V248's one-BN / sqrt(width) architecture.
        CanonicalContinuousMATD3.__init__(self, config, observation_dim, state_dim, device)
        if len(config.matd3.hidden_sizes) != 2:
            raise ValueError("V255 MATD3 ActorHiddenBN requires exactly two hidden layers")
        actors = []
        for vanilla in self.actors:
            first, relu1, second, relu2, head = list(vanilla)
            if not (isinstance(first, nn.Linear) and isinstance(second, nn.Linear)
                    and isinstance(head, nn.Linear) and isinstance(relu1, nn.ReLU)
                    and isinstance(relu2, nn.ReLU)):
                raise TypeError("Expected canonical Linear-ReLU-Linear-ReLU-Linear actor")
            actors.append(nn.Sequential(
                first, nn.BatchNorm1d(first.out_features), relu1,
                second, nn.BatchNorm1d(second.out_features), relu2,
                head,
            ))
        self.actors = nn.ModuleList(actors).to(self.device)
        self.target_actors = deepcopy(self.actors).requires_grad_(False).eval()
        self.actor_opts = [torch.optim.Adam(m.parameters(), lr=config.matd3.learning_rate)
                           for m in self.actors]
        self._eval_ticks = None
        self._logits = None
        for actor in self.actors:
            actor.register_forward_hook(self._capture)

    def end_eval_diagnostics(self):
        if self._eval_ticks is None or not self._eval_ticks:
            raise ValueError("No deterministic evaluation ticks recorded")
        sat, axes, abs_z, outside, live, norm, nonfinite = torch.stack(
            self._eval_ticks).sum(dim=0).tolist()
        self._eval_ticks = None
        counts = [[int(actor[i].num_batches_tracked) for i in (1, 4)] for actor in self.actors]
        return dict(
            sat_pct=100 * sat / axes if axes else 0.0,
            live_axes=int(axes), abs_z=abs_z / axes if axes else 0.0,
            outside_unit_disk_pct=100 * outside / live if live else 0.0,
            raw_action_norm_mean=norm / live if live else 0.0,
            nonfinite=int(nonfinite), bn_num_batches=counts,
            target_buffers_equal=all(
                torch.equal(v, self.target_actors.get_buffer(k))
                for k, v in self.actors.named_buffers()),
        )
