"""Compact CCLR-style Python environment context for V426 reward shaping (91D obs).

This single file serves as the typed environment description ``C`` in the
CCLR workflow (Wang & Gu, IEEE IoTJ 2025, Fig. 3 & Eq. 26-28). An LLM
generating a Python reward function ``compute_reward_delta(ctx)`` only needs
to read ``EnvRewardContext`` below—never raw NVIDIA Warp ``@wp.kernel`` code.

All tensor fields are zero-copy PyTorch views or pre-reset GPU snapshots
aligned to the batch dimension ``(num_envs,)`` (or ``(num_envs, num_agents)``
for per-UAV states) so reward evaluation adds zero host-device syncs and
preserves the fixed 91D Actor observation contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class EnvRewardContext:
    """Per-step vectorized mission & FANET state exposed to Python/LLM reward functions.

    Attributes:
        base_reward: Active V425 mission + safety reward ``r1 + r2 + r3 + r4``, shape ``(N,)``.
        blackout_staleness_norm: Per-UAV bounded Xue-2026 blackout dwell
            ``min(1, theta_u(t) * dt_s / theta_f_s)`` in ``[0, 1]``, shape ``(N, K)``.
        alive_mask: Per-UAV alive indicator (``battery > 0``) pre-reset, shape ``(N, K)`` bool.
        mean_aoi_steps: Alive-UAV mean blackout age in steps from ``info['aoi']``, shape ``(N,)``.
        coverage_ratio: Fraction of true targets confirmed at GCS in ``[0, 1]``, shape ``(N,)``.
        gcs_info_gain: Stepwise GCS Dempster-Shafer information gain, shape ``(N,)``.
        gcs_offered: Data packets offered toward GCS this step, shape ``(N,)``.
        gcs_received: Data packets received at GCS this step, shape ``(N,)``.
        mac_retry_timeouts: IEEE 802.11 CSMA/CA MAC retry/timeout events this step, shape ``(N,)``.
        radio_energy_j: Stepwise fleet RF transmit/idle energy in Joules, shape ``(N,)``.
        collision_events: Stepwise collision violation count, shape ``(N,)``.
        oob_events: Stepwise out-of-bounds attempt count, shape ``(N,)``.
        step_idx: Current outer environment step index (1-based).
        horizon: Episode horizon in steps (default 200).
        num_agents: Fleet size ``K`` (default 6).
        theta_f_s: Freshness ceiling ``theta_f`` in seconds (default 30.0).
        dt_s: Control step duration in seconds (default 1.0).
    """

    base_reward: torch.Tensor
    blackout_staleness_norm: torch.Tensor
    alive_mask: torch.Tensor
    mean_aoi_steps: torch.Tensor
    coverage_ratio: torch.Tensor
    gcs_info_gain: torch.Tensor
    gcs_offered: torch.Tensor
    gcs_received: torch.Tensor
    mac_retry_timeouts: torch.Tensor
    radio_energy_j: torch.Tensor
    collision_events: torch.Tensor
    oob_events: torch.Tensor
    step_idx: int
    horizon: int = 200
    num_agents: int = 6
    theta_f_s: float = 30.0
    dt_s: float = 1.0


class PreResetBlackoutCaptureV426:
    """Captures pre-reset ``blackout_staleness_norm`` and alive mask before ``auto_reset_gpu``."""

    def __init__(self, env: Any, *, num_agents: int = 6) -> None:
        self.env = env
        self.world = getattr(env, 'world', None)
        self.num_agents = int(num_agents)
        self.staleness_norm: torch.Tensor | None = None
        self.alive_mask: torch.Tensor | None = None
        self._original = None
        self._wrapped = self._capture_then_reset
        if self.world is not None and hasattr(self.world, 'auto_reset_gpu'):
            self._original = self.world.auto_reset_gpu
            self.world.auto_reset_gpu = self._wrapped

    @torch.no_grad()
    def capture(self) -> None:
        if self.world is None:
            return
        from zhang_xue.gpu.state_v67 import wp

        bufs = self.world.buffers
        if 'blackout_staleness_norm' in bufs:
            self.staleness_norm = (
                wp.to_torch(bufs['blackout_staleness_norm'])[:, : self.num_agents]
                .to(torch.float32)
                .detach()
                .clone()
            )
        if 'battery' in bufs:
            self.alive_mask = (
                wp.to_torch(bufs['battery'])[:, : self.num_agents] > 0.0
            ).detach().clone()

    def _capture_then_reset(self) -> Any:
        self.capture()
        return self._original()

    def uninstall(self) -> None:
        if self._original is not None and self.world is not None:
            if getattr(self.world, 'auto_reset_gpu', None) == self._wrapped:
                self.world.auto_reset_gpu = self._original
        self._original = None


def _info_tensor(info: dict[str, Any], key: str, ref: torch.Tensor) -> torch.Tensor:
    val = info.get(key)
    if isinstance(val, torch.Tensor):
        return val.detach().to(device=ref.device, dtype=torch.float32)
    return torch.zeros_like(ref, dtype=torch.float32)


@torch.no_grad()
def build_env_reward_context(
    base_reward: torch.Tensor,
    info: dict[str, Any],
    *,
    step_idx: int,
    horizon: int = 200,
    num_agents: int = 6,
    theta_f_s: float = 30.0,
    dt_s: float = 1.0,
    capture: PreResetBlackoutCaptureV426 | None = None,
) -> EnvRewardContext:
    """Assemble an ``EnvRewardContext`` from ``env.step`` outputs and pre-reset snapshot."""
    ref = base_reward.detach()
    aoi_steps = _info_tensor(info, 'aoi', ref)
    if capture is not None and capture.staleness_norm is not None:
        staleness = capture.staleness_norm.to(device=ref.device, dtype=torch.float32)
    else:
        norm_scalar = torch.clamp(aoi_steps * float(dt_s) / max(1e-6, float(theta_f_s)), 0.0, 1.0)
        staleness = norm_scalar.unsqueeze(-1).expand(-1, int(num_agents)).contiguous()

    if capture is not None and capture.alive_mask is not None:
        alive = capture.alive_mask.to(device=ref.device, dtype=torch.bool)
    else:
        alive = torch.ones((ref.shape[0], int(num_agents)), device=ref.device, dtype=torch.bool)

    return EnvRewardContext(
        base_reward=ref,
        blackout_staleness_norm=staleness,
        alive_mask=alive,
        mean_aoi_steps=aoi_steps,
        coverage_ratio=_info_tensor(info, 'coverage', ref),
        gcs_info_gain=_info_tensor(info, 'gcs_information_gain', ref),
        gcs_offered=_info_tensor(info, 'gcs_offered', ref),
        gcs_received=_info_tensor(info, 'gcs_received', ref),
        mac_retry_timeouts=_info_tensor(info, 'mac_retry_timeouts', ref),
        radio_energy_j=_info_tensor(info, 'radio_energy_j', ref),
        collision_events=_info_tensor(info, 'collision', ref),
        oob_events=_info_tensor(info, 'out_of_bounds', ref),
        step_idx=int(step_idx),
        horizon=int(horizon),
        num_agents=int(num_agents),
        theta_f_s=float(theta_f_s),
        dt_s=float(dt_s),
    )
