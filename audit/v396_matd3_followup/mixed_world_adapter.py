"""Measured CPU World / CUDA learner bridge for audit experiments only.

The inherited World and all physical/network kernels remain on CPU. Transfers
are explicit and synchronizing; this is not a zero-sync or full-CUDA pipeline.
Subclassing preserves the runner's real-World metric definitions and matured
PDR aggregation. This diagnostic is not a supported full-session checkpoint API.
"""
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


class BridgedWarpCPUEnv(WarpOneHopZeroSyncAdapter):
    def __init__(self, *, learner_device, **kwargs):
        self.learner_device = torch.device(learner_device)
        super().__init__(device="cpu", **kwargs)

    @torch.no_grad()
    def reset(self, seed=None):
        return super().reset(seed=seed).to(self.learner_device)

    @torch.no_grad()
    def step(self, cont_action, disc_action, *, auto_reset=True):
        result = super().step(cont_action.to("cpu"), disc_action.to("cpu"),
                              auto_reset=auto_reset)
        return _to_device(result, self.learner_device)
