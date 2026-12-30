"""GPU-resident FP32 on-policy rollout buffer for MAPPO with session checkpointing."""
from __future__ import annotations

from typing import Any, Dict, Optional, Union

import torch

_SCHEMA = "V426_MAPPO_ROLLOUT_BUFFER_1"


class OnPolicyRolloutBufferFP32:
    """Fixed-horizon `(T, num_envs, num_agents, ...)` on-policy buffer in strict FP32."""

    def __init__(
        self,
        *,
        rollout_steps: int,
        num_envs: int,
        num_agents: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int,
        device: Union[str, torch.device],
    ) -> None:
        if rollout_steps < 1 or num_envs < 1 or num_agents < 1:
            raise ValueError("rollout_steps, num_envs, and num_agents must be >= 1")
        self.rollout_steps = int(rollout_steps)
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.device = torch.device(device)
        t, e, n = self.rollout_steps, self.num_envs, self.num_agents
        self.obs = torch.zeros((t, e, n, self.obs_dim), dtype=torch.float32, device=self.device)
        self.u_cont = torch.zeros((t, e, n, self.cont_dim), dtype=torch.float32, device=self.device)
        self.act_cont = torch.zeros((t, e, n, self.cont_dim), dtype=torch.float32, device=self.device)
        self.act_disc = torch.zeros((t, e, n), dtype=torch.int64, device=self.device)
        self.old_log_prob = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.bootstrap_values = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.terminated = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.truncated = torch.zeros((t, e, n), dtype=torch.float32, device=self.device)
        self.alive = torch.zeros((t, e, n), dtype=torch.bool, device=self.device)
        self.ptr: int = 0

    def __len__(self) -> int:
        return self.ptr * self.num_envs

    def is_full(self) -> bool:
        return self.ptr >= self.rollout_steps

    def reset(self) -> None:
        self.ptr = 0

    @torch.no_grad()
    def add_step(
        self,
        *,
        obs: torch.Tensor,
        u_cont: torch.Tensor,
        act_cont: torch.Tensor,
        act_disc: Optional[torch.Tensor],
        old_log_prob: torch.Tensor,
        values: torch.Tensor,
        bootstrap_values: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        alive: torch.Tensor,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("OnPolicyRolloutBufferFP32 is full; call reset() after update")
        idx = self.ptr
        self.obs[idx].copy_(obs.to(device=self.device, dtype=torch.float32))
        self.u_cont[idx].copy_(u_cont.to(device=self.device, dtype=torch.float32))
        self.act_cont[idx].copy_(act_cont.to(device=self.device, dtype=torch.float32))
        if act_disc is not None:
            self.act_disc[idx].copy_(act_disc.to(device=self.device, dtype=torch.int64))
        else:
            self.act_disc[idx].zero_()
        self.old_log_prob[idx].copy_(old_log_prob.to(device=self.device, dtype=torch.float32))
        self.values[idx].copy_(values.to(device=self.device, dtype=torch.float32))
        self.bootstrap_values[idx].copy_(bootstrap_values.to(device=self.device, dtype=torch.float32))
        rew = reward.to(device=self.device, dtype=torch.float32)
        if rew.ndim == 1:
            rew = rew.unsqueeze(-1).expand(-1, self.num_agents)
        self.rewards[idx].copy_(rew)
        term = terminated.to(device=self.device, dtype=torch.float32)
        if term.ndim == 1:
            term = term.unsqueeze(-1).expand(-1, self.num_agents)
        self.terminated[idx].copy_(term)
        trunc = truncated.to(device=self.device, dtype=torch.float32)
        if trunc.ndim == 1:
            trunc = trunc.unsqueeze(-1).expand(-1, self.num_agents)
        self.truncated[idx].copy_(trunc)
        self.alive[idx].copy_(alive.to(device=self.device, dtype=torch.bool))
        self.ptr += 1

    def _tensor_fields(self) -> tuple[str, ...]:
        return (
            "obs", "u_cont", "act_cont", "act_disc", "old_log_prob",
            "values", "bootstrap_values", "rewards", "terminated", "truncated", "alive",
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema": _SCHEMA,
            "dims": (
                self.rollout_steps, self.num_envs, self.num_agents,
                self.obs_dim, self.cont_dim, self.disc_dim,
            ),
            "ptr": int(self.ptr),
            **{k: getattr(self, k).detach().cpu().clone() for k in self._tensor_fields()},
        }

    def validate_state_dict(self, state: Any) -> None:
        expected_dims = (
            self.rollout_steps, self.num_envs, self.num_agents,
            self.obs_dim, self.cont_dim, self.disc_dim,
        )
        if not isinstance(state, dict) or state.get("schema") != _SCHEMA:
            raise ValueError("Invalid MAPPO rollout buffer checkpoint schema")
        if tuple(state.get("dims", ())) != expected_dims:
            raise ValueError("MAPPO rollout buffer checkpoint dimensions mismatch")
        ptr = state.get("ptr")
        if type(ptr) is not int or not (0 <= ptr <= self.rollout_steps):
            raise ValueError(f"MAPPO rollout buffer checkpoint invalid ptr: {ptr!r}")
        for k in self._tensor_fields():
            src = state.get(k)
            dst = getattr(self, k)
            if not isinstance(src, torch.Tensor) or src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError(f"MAPPO rollout buffer checkpoint {k} shape/dtype mismatch")
            if src.is_floating_point() and ptr > 0 and not bool(torch.isfinite(src[:ptr]).all()):
                raise ValueError(f"MAPPO rollout buffer checkpoint {k} contains nonfinite values")

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.ptr = int(state["ptr"])
        for k in self._tensor_fields():
            getattr(self, k).copy_(state[k].to(device=self.device))


__all__ = ["OnPolicyRolloutBufferFP32"]
