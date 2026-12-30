"""Physics-exact one-time staggered phase reset for training-only episode smoothing.

Starts every training environment genuinely at episode_step=0 (preserving t=0
observation_sha256 and AoI/cooldown physics), then selectively resets interleaved
cohorts c=1..P-1 once at warmup steps step = c * (horizon // P). Those warmup
resets are marked truncated in replay (bootstrap=1, zero TD bias) and cleared
from Fig.10 accumulators without logging, so subsequent full-horizon episodes
complete uniformly every (horizon // P) vector steps.
"""
from __future__ import annotations

import torch
import warp as wp


def resolve_stagger_phases(
    config,
    *,
    num_envs: int,
    horizon: int,
    profile: str,
) -> int:
    raw = getattr(config, 'training_stagger_phases', 1)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f'training_stagger_phases must be an integer >= 1, got {raw!r}')
    if raw == 1:
        return 1
    compatible = (num_envs >= raw and horizon >= raw and horizon % raw == 0)
    if not compatible:
        if profile == 'smoke':
            return 1
        raise ValueError(
            f'training_stagger_phases={raw} requires num_envs >= {raw}, '
            f'horizon >= {raw}, and horizon % {raw} == 0 '
            f'(got num_envs={num_envs}, horizon={horizon})'
        )
    return raw


def stagger_reset_mask(
    step: int,
    *,
    num_envs: int,
    horizon: int,
    phases: int,
    done: torch.Tensor,
) -> torch.Tensor | None:
    if phases <= 1 or step <= 0 or step >= horizon:
        return None
    stride = horizon // phases
    if stride <= 0 or step % stride != 0:
        return None
    cohort = step // stride
    if not (1 <= cohort < phases):
        return None
    env_ids = torch.arange(num_envs, device=done.device, dtype=torch.int64)
    return (env_ids % phases == cohort) & (~done.to(torch.bool))


def stagger_active_diag_mask(
    step: int, *, num_envs: int, horizon: int, phases: int, device: torch.device,
) -> torch.Tensor | None:
    """True for envs NOT in a pre-stagger warmup segment that will be cut short."""
    if phases <= 1 or step <= 0 or step >= horizon:
        return None
    stride = horizon // phases
    if stride <= 0:
        return None
    env_ids = torch.arange(num_envs, device=device, dtype=torch.int64)
    cohorts = env_ids % phases
    return (cohorts == 0) | (step > cohorts * stride)


def apply_stagger_reset_v425(
    env,
    obs: torch.Tensor,
    mask: torch.Tensor,
    *,
    fig=None,
    rollout=None,
) -> torch.Tensor:
    """Selectively reset masked training envs without touching unmasked envs or Fig10 counts."""
    mask_bool = mask.to(device=obs.device, dtype=torch.bool)
    if tuple(mask_bool.shape) != (env.num_envs,):
        raise ValueError(f'Invalid stagger reset mask shape {tuple(mask_bool.shape)}')
    if env.device.type == 'cpu' and not bool(mask_bool.any()):
        return obs

    mask_u8 = mask_bool.to(dtype=torch.uint8).contiguous()
    mask_wp = wp.from_torch(mask_u8)
    env.world._suppress_v313_record_once = True
    try:
        env.world._reset_with_device_mask(mask_wp)
    finally:
        env.world._suppress_v313_record_once = False

    mask_2d = mask_bool.unsqueeze(-1)
    with torch.inference_mode(False), torch.no_grad():
        env._prev_retry.masked_fill_(mask_bool, 0.0)
        env.prior_hello.masked_fill_(mask_2d, env._init_power_w)
        env.prior_data.masked_fill_(mask_2d, env._init_power_w)
        if env.prior_ack is not None:
            env.prior_ack.masked_fill_(mask_2d, env._init_power_w)

    if env.compact_obs and env.learned_ack_power_v392 and env.world.logmf == env.world.logme:
        refreshed = env._read_obs(only_reset_mask=mask_wp)
    else:
        refreshed = env._read_obs()
    obs_mask = mask_bool.view(mask_bool.shape[0], *([1] * (obs.ndim - 1)))
    new_obs = torch.where(obs_mask, refreshed, obs)

    if fig is not None:
        fig.reset_accumulators(mask_bool)
    if rollout is not None and hasattr(rollout, 'previous'):
        for key, prev in rollout.previous.items():
            rollout.previous[key] = torch.where(mask_bool.to(prev.device), torch.zeros_like(prev), prev)
    return new_obs
