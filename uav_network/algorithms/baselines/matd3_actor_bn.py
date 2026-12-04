"""Opt-in independent MATD3 actor BatchNorm with fixed feature scaling."""
from copy import deepcopy
from math import sqrt

import torch
from torch import nn

from .canonical_continuous import CanonicalContinuousMATD3


class _Scale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.factor = 1.0 / sqrt(width)

    def forward(self, features):
        return features * self.factor


class MATD3ActorBN(CanonicalContinuousMATD3):
    """Normalize the last hidden representation, not the logits or critics."""

    checkpoint_format = "v248_matd3_actor_bn_scaled_v1"

    def __init__(self, config, observation_dim, state_dim, device="cpu"):
        super().__init__(config, observation_dim, state_dim, device)
        width = int(config.matd3.hidden_sizes[-1])
        self.actors = nn.ModuleList(
            nn.Sequential(*list(actor)[:-1],
                          nn.Sequential(nn.BatchNorm1d(width), _Scale(width)).to(self.device),
                          actor[-1])
            for actor in self.actors
        )
        self.target_actors = deepcopy(self.actors).requires_grad_(False).eval()
        self.actor_opts = [torch.optim.Adam(actor.parameters(), lr=config.matd3.learning_rate)
                           for actor in self.actors]
        self._eval_ticks = None
        self._logits = None
        for actor in self.actors:
            actor.register_forward_hook(self._capture)

    def _capture(self, module, inputs, logits):
        if self._logits is not None:
            self._logits.append(logits.detach())

    def start_eval_diagnostics(self):
        self._eval_ticks = []

    def end_eval_diagnostics(self):
        counts = torch.stack(self._eval_ticks).sum(dim=0).tolist()
        self._eval_ticks = None
        sat, axes, abs_z, outside, live, norm, nonfinite = counts
        batches = [int(actor[-2][0].num_batches_tracked) for actor in self.actors]
        return dict(sat_pct=100 * sat / axes, live_axes=int(axes), abs_z=abs_z / axes,
                    outside_unit_disk_pct=100 * outside / live, raw_action_norm_mean=norm / live,
                    nonfinite=int(nonfinite), bn_num_batches=batches,
                    target_buffers_equal=all(torch.equal(v, self.target_actors.get_buffer(k))
                                             for k, v in self.actors.named_buffers()))

    def act_batch(self, observations, deterministic=False, step=0, *, return_tensors=False):
        record = deterministic and self._eval_ticks is not None
        self._logits = [] if record else None
        was_training = self.actors.training
        self.actors.eval()
        try:
            action = super().act_batch(observations, deterministic, step, return_tensors=return_tensors)
            if record:
                with torch.no_grad():
                    z = torch.stack(self._logits, dim=1)
                    a = z.tanh()
                    live = torch.as_tensor(observations, device=self.device)[..., 9] > .5
                    norm = a.norm(dim=-1)
                    self._eval_ticks.append(torch.stack((
                        ((a.abs() > .99) & live[..., None]).sum(), 2 * live.sum(),
                        (z.abs() * live[..., None]).sum(), ((norm > 1) & live).sum(),
                        live.sum(), (norm * live).sum(), (~torch.isfinite(a)).sum(),
                    )))
            return action
        finally:
            self._logits = None
            self.actors.train(was_training)

    def update(self, batch):
        if self.updates % self.policy_delay == self.policy_delay - 1 and len(batch["observation"]) < 2:
            raise ValueError("MATD3 actor BatchNorm requires at least two rows per actor update")
        self.actors.train()
        self.target_actors.eval()
        metrics = super().update(batch)
        if "actor_loss" in metrics:
            with torch.no_grad():
                for name, value in self.actors.named_buffers():
                    self.target_actors.get_buffer(name).copy_(value)
        return metrics
