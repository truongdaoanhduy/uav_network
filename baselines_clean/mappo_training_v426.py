"""Helper module isolating MAPPO rollout-buffer & update wiring from training_v424.py."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from baselines_clean.mappo_buffer_v426 import OnPolicyRolloutBufferFP32
from baselines_clean.unified_e2e_agents_v414 import build_replay_buffer


def build_training_buffer_v426(args: Any, model: Any, device: torch.device) -> Any:
    """Create GPU on-policy rollout buffer for MAPPO or ring replay for off-policy."""
    if args.algo == "mappo":
        return OnPolicyRolloutBufferFP32(
            rollout_steps=int(model.cfg.rollout_steps),
            num_envs=int(args.num_envs),
            num_agents=6,
            obs_dim=91,
            cont_dim=5,
            disc_dim=8,
            device=device,
        )
    return build_replay_buffer(
        args.num_envs,
        args.replay_steps_per_env,
        6,
        91,
        5,
        8,
        device,
        boundary_capacity=int(args.boundary_capacity),
    )


def mappo_record_and_maybe_update_v426(
    model: Any,
    buffer: OnPolicyRolloutBufferFP32,
    *,
    obs: torch.Tensor,
    u_cont: torch.Tensor,
    cont: torch.Tensor,
    disc: Optional[torch.Tensor],
    old_log_prob: torch.Tensor,
    values: torch.Tensor,
    nxt: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
) -> Tuple[Optional[Dict[str, torch.Tensor]], int]:
    """Append one rollout step with pre-reset V(nxt) bootstrap and run PPO when full."""
    alive = model.adapter.get_alive_mask(obs)
    boot_values = model.evaluate_value(nxt)
    buffer.add_step(
        obs=obs,
        u_cont=u_cont,
        act_cont=cont,
        act_disc=disc,
        old_log_prob=old_log_prob,
        values=values,
        bootstrap_values=boot_values,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        alive=alive,
    )
    if not buffer.is_full():
        return None, 0
    prev_updates = int(model.update_steps)
    metrics = model.update_from_rollout(buffer)
    buffer.reset()
    return metrics, int(model.update_steps) - prev_updates


__all__ = ["build_training_buffer_v426", "mappo_record_and_maybe_update_v426"]
