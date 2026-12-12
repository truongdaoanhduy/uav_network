"""Lossless strict-FP32, zero-sync 2D GPU Ring Replay Buffer (1M+ transitions).

Design locked by Adjudicators 2C & 3C:
- Strict IEEE-754 ``torch.float32`` for all continuous tensors (never FP16).
- 2D ring layout ``(T, E, N, obs_dim)`` with contiguous zero-strided writes along axis 0.
- Lossless ``next_obs`` reconstruction without duplicating ``obs``:
  * Normal transitions read ``obs[(t + 1) % T, e]``.
  * Terminal/truncated boundary transitions store their true pre-reset ``next_obs`` in a
    fixed-size boundary ring ``(F + 1, N, obs_dim)`` (row ``F`` is a branchless sink row)
    indexed by a monotonic ``int32`` write counter ``boundary_id[t, e]``.
  * Branchless valid-mask protection excludes the active write frontier ``(t_ptr - 1) % T``
    and detects/resamples any overwritten boundary slots with zero CPU-GPU syncs.
- Optional FastTD3 ``playground_mode`` privileged state delta ``(T, E, privileged_dim)``.
- Strict separation of ``terminated`` vs ``truncated`` (both stored as ``uint8``).
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch


def estimate_vram_bytes(
    *,
    num_envs: int = 1024,
    time_capacity: int = 977,
    num_agents: int = 6,
    obs_dim: int = 90,
    cont_dim: int = 4,
    disc_dim: int = 8,
    boundary_capacity: int = 32768,
    privileged_dim: int = 0,
    per_agent_reward: bool = False,
) -> Dict[str, int]:
    """Compute exact byte-level VRAM footprint for ``GpuRingReplayFP32``.

    Returns a dictionary of per-tensor byte counts plus ``total_bytes``.
    """
    te = time_capacity * num_envs
    f_plus_1 = boundary_capacity + 1

    breakdown: Dict[str, int] = {
        "obs": te * num_agents * obs_dim * 4,
        "act_cont": te * num_agents * cont_dim * 4,
        "act_disc": (te * num_agents * 1) if disc_dim > 0 else 0,
        "reward": te * (num_agents if per_agent_reward else 1) * 4,
        "terminated": te * 1,
        "truncated": te * 1,
        "boundary_id": te * 4,
        "boundary_next_obs": f_plus_1 * num_agents * obs_dim * 4,
        "privileged": (te * privileged_dim * 4) if privileged_dim > 0 else 0,
        "boundary_next_priv": (f_plus_1 * privileged_dim * 4) if privileged_dim > 0 else 0,
    }
    breakdown["total_bytes"] = sum(breakdown.values())
    return breakdown


class GpuRingReplayFP32:
    """Zero-sync, strict-FP32 2D ring replay buffer for vectorized GPU MARL.

    Default configuration (``E=1024, T=977, N=6, obs_dim=90, cont_dim=4, disc_dim=8,
    F=32768``) stores ``1,000,448`` transitions in ``~2.183 GiB`` of FP32 VRAM.
    """

    def __init__(
        self,
        *,
        num_envs: int = 1024,
        time_capacity: int = 977,
        num_agents: int = 6,
        obs_dim: int = 90,
        cont_dim: int = 4,
        disc_dim: int = 8,
        boundary_capacity: int = 32768,
        privileged_dim: int = 0,
        per_agent_reward: bool = False,
        resample_passes: int = 3,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        if num_envs <= 0 or time_capacity < 2:
            raise ValueError("num_envs must be > 0 and time_capacity must be >= 2.")
        if num_agents <= 0 or obs_dim <= 0 or cont_dim <= 0:
            raise ValueError("num_agents, obs_dim, and cont_dim must be positive.")
        if disc_dim < 0 or privileged_dim < 0:
            raise ValueError("disc_dim and privileged_dim must be non-negative.")
        if boundary_capacity < num_envs:
            raise ValueError(
                f"boundary_capacity ({boundary_capacity}) must be >= num_envs ({num_envs}) "
                "to guarantee collision-free parallel boundary writes."
            )

        self.num_envs = int(num_envs)
        self.time_capacity = int(time_capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.boundary_capacity = int(boundary_capacity)
        self.privileged_dim = int(privileged_dim)
        self.per_agent_reward = bool(per_agent_reward)
        self.resample_passes = max(0, int(resample_passes))
        self.device = torch.device(device)

        t_cap = self.time_capacity
        e_cap = self.num_envs
        n_ag = self.num_agents
        f_cap = self.boundary_capacity

        # Primary 2D ring tensors: contiguous axis-0 writes [t_ptr] -> (E, ...)
        self.obs = torch.empty(
            (t_cap, e_cap, n_ag, self.obs_dim), dtype=torch.float32, device=self.device
        )
        self.act_cont = torch.empty(
            (t_cap, e_cap, n_ag, self.cont_dim), dtype=torch.float32, device=self.device
        )
        self.act_disc: Optional[torch.Tensor] = (
            torch.empty((t_cap, e_cap, n_ag), dtype=torch.uint8, device=self.device)
            if self.disc_dim > 0
            else None
        )
        rew_shape = (t_cap, e_cap, n_ag) if self.per_agent_reward else (t_cap, e_cap)
        self.reward = torch.empty(rew_shape, dtype=torch.float32, device=self.device)
        self.terminated = torch.empty((t_cap, e_cap), dtype=torch.uint8, device=self.device)
        self.truncated = torch.empty((t_cap, e_cap), dtype=torch.uint8, device=self.device)

        # Boundary ring: -1 means normal transition (next_obs is obs[(t+1)%T, e]).
        # >= 0 stores monotonic boundary write ID; physical slot is id % F.
        # Row F is a branchless sink row for non-boundary writes.
        self.boundary_id = torch.full(
            (t_cap, e_cap), -1, dtype=torch.int32, device=self.device
        )
        self.boundary_next_obs = torch.empty(
            (f_cap + 1, n_ag, self.obs_dim), dtype=torch.float32, device=self.device
        )

        # Optional privileged state delta (FastTD3 playground_mode)
        if self.privileged_dim > 0:
            self.privileged: Optional[torch.Tensor] = torch.empty(
                (t_cap, e_cap, self.privileged_dim), dtype=torch.float32, device=self.device
            )
            self.boundary_next_priv: Optional[torch.Tensor] = torch.empty(
                (f_cap + 1, self.privileged_dim), dtype=torch.float32, device=self.device
            )
        else:
            self.privileged = None
            self.boundary_next_priv = None

        # Pre-allocated device constants for zero-sync branchless indexing
        self._boundary_ptr = torch.zeros((), dtype=torch.int64, device=self.device)
        self._sink_slot = torch.tensor(f_cap, dtype=torch.int64, device=self.device)
        self._neg_one_i32 = torch.tensor(-1, dtype=torch.int32, device=self.device)

        # Host-side step counters (updated in Python; never read from GPU)
        self._t_ptr: int = 0
        self._total_steps: int = 0

    @property
    def capacity(self) -> int:
        """Total allocated transition slots (T * E)."""
        return self.time_capacity * self.num_envs

    @property
    def valid_time_steps(self) -> int:
        """Number of sampleable time slices (excluding the active write frontier)."""
        if self._total_steps < 2:
            return 0
        return min(self._total_steps, self.time_capacity) - 1

    def __len__(self) -> int:
        """Number of sampleable transitions currently in the ring."""
        return self.valid_time_steps * self.num_envs

    def estimate_vram_bytes(self) -> Dict[str, int]:
        """Return exact byte breakdown of this buffer's VRAM allocation."""
        return estimate_vram_bytes(
            num_envs=self.num_envs,
            time_capacity=self.time_capacity,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            boundary_capacity=self.boundary_capacity,
            privileged_dim=self.privileged_dim,
            per_agent_reward=self.per_agent_reward,
        )

    @torch.no_grad()
    def reset(self) -> None:
        """Clear replay pointers without reallocating GPU memory."""
        self._t_ptr = 0
        self._total_steps = 0
        self._boundary_ptr.zero_()
        self.boundary_id.fill_(-1)

    @torch.no_grad()
    def add_step(
        self,
        obs: torch.Tensor,
        act_cont: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        *,
        act_disc: Optional[torch.Tensor] = None,
        privileged: Optional[torch.Tensor] = None,
        next_privileged: Optional[torch.Tensor] = None,
    ) -> None:
        """Append one vectorized environment step (E transitions) with zero CPU-GPU syncs.

        Args:
            obs: ``(E, N, obs_dim)`` FP32 observations at time ``t``.
            act_cont: ``(E, N, cont_dim)`` FP32 continuous actions.
            reward: ``(E,)`` or ``(E, N)`` FP32 rewards.
            next_obs: ``(E, N, obs_dim)`` FP32 true post-step observations (pre-reset for
                done environments). Only copied into the boundary ring for done envs.
            terminated: ``(E,)`` boolean/uint8/float true termination flags (bootstrap = 0).
            truncated: ``(E,)`` boolean/uint8/float time-limit truncation flags (bootstrap = 1).
            act_disc: Optional ``(E, N)`` discrete action indices (required if ``disc_dim > 0``).
            privileged: Optional ``(E, privileged_dim)`` FP32 privileged state at time ``t``.
            next_privileged: Optional ``(E, privileged_dim)`` FP32 true pre-reset privileged
                next state (required if ``privileged_dim > 0``).
        """
        t = self._t_ptr

        # Contiguous zero-strided slice writes along axis 0
        self.obs[t].copy_(obs.to(dtype=torch.float32))
        self.act_cont[t].copy_(act_cont.to(dtype=torch.float32))
        if self.act_disc is not None:
            if act_disc is None:
                raise ValueError("act_disc must be provided when disc_dim > 0.")
            self.act_disc[t].copy_(act_disc.to(dtype=torch.uint8))
        self.reward[t].copy_(reward.to(dtype=torch.float32))

        term_bool = terminated.to(dtype=torch.bool)
        trunc_bool = truncated.to(dtype=torch.bool)
        self.terminated[t].copy_(term_bool.to(dtype=torch.uint8))
        self.truncated[t].copy_(trunc_bool.to(dtype=torch.uint8))

        if self.privileged is not None:
            if privileged is None or next_privileged is None:
                raise ValueError(
                    "privileged and next_privileged must be provided when privileged_dim > 0."
                )
            self.privileged[t].copy_(privileged.to(dtype=torch.float32))

        # Branchless boundary ring insertion for terminal or truncated transitions
        is_boundary = term_bool | trunc_bool
        ranks = torch.cumsum(is_boundary.to(dtype=torch.int64), dim=0) - 1
        wids = self._boundary_ptr + ranks
        slots = torch.where(
            is_boundary,
            torch.remainder(wids, self.boundary_capacity),
            self._sink_slot,
        )

        self.boundary_next_obs[slots] = next_obs.to(dtype=torch.float32)
        if self.boundary_next_priv is not None and next_privileged is not None:
            self.boundary_next_priv[slots] = next_privileged.to(dtype=torch.float32)

        stored_id = torch.where(is_boundary, wids.to(dtype=torch.int32), self._neg_one_i32)
        self.boundary_id[t].copy_(stored_id)
        self._boundary_ptr.add_(is_boundary.sum(dtype=torch.int64))

        self._t_ptr = (t + 1) % self.time_capacity
        self._total_steps += 1

    def _draw_indices(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw uniform ``(t_idx, e_idx)`` excluding the active write frontier."""
        if self._total_steps < self.time_capacity:
            # Valid time slices are [0, _total_steps - 2]; frontier is _total_steps - 1.
            t_idx = torch.randint(
                0, self._total_steps - 1, (batch_size,), dtype=torch.int64, device=self.device
            )
        else:
            # Ring is full: valid time slices are all T - 1 slices except (t_ptr - 1) % T.
            offset = torch.randint(
                0, self.time_capacity - 1, (batch_size,), dtype=torch.int64, device=self.device
            )
            t_idx = torch.remainder(self._t_ptr + offset, self.time_capacity)

        e_idx = torch.randint(
            0, self.num_envs, (batch_size,), dtype=torch.int64, device=self.device
        )
        return t_idx, e_idx

    @torch.no_grad()
    def sample(self, batch_size: int = 2048) -> Dict[str, torch.Tensor]:
        """Sample a uniform FP32 minibatch with zero CPU-GPU syncs.

        Returns a dict containing:
        - ``obs``: ``(B, N, obs_dim)`` FP32
        - ``next_obs``: ``(B, N, obs_dim)`` FP32
        - ``act_cont``: ``(B, N, cont_dim)`` FP32
        - ``act_disc``: ``(B, N)`` uint8 (present only when ``disc_dim > 0``)
        - ``reward``: ``(B,)`` or ``(B, N)`` FP32
        - ``terminated``: ``(B,)`` FP32 (0.0 or 1.0)
        - ``truncated``: ``(B,)`` FP32 (0.0 or 1.0)
        - ``valid_mask``: ``(B,)`` bool (False only if a sampled boundary slot was overwritten
          even after branchless resampling)
        - ``privileged`` / ``next_privileged``: ``(B, privileged_dim)`` FP32 (when enabled)
        """
        if self._total_steps < 2:
            raise RuntimeError(
                "GpuRingReplayFP32 requires at least 2 added steps before sampling "
                "so non-boundary transitions have a valid next_obs."
            )

        min_valid_wid = self._boundary_ptr - self.boundary_capacity
        t_idx, e_idx = self._draw_indices(batch_size)
        bid = self.boundary_id[t_idx, e_idx].to(dtype=torch.int64)
        overwritten = (bid >= 0) & (bid < min_valid_wid)

        # Branchless GPU resampling for any overwritten boundary slots (zero host sync)
        for _ in range(self.resample_passes):
            alt_t, alt_e = self._draw_indices(batch_size)
            t_idx = torch.where(overwritten, alt_t, t_idx)
            e_idx = torch.where(overwritten, alt_e, e_idx)
            bid = self.boundary_id[t_idx, e_idx].to(dtype=torch.int64)
            overwritten = (bid >= 0) & (bid < min_valid_wid)

        valid_mask = ~overwritten
        is_boundary = (bid >= 0) & valid_mask

        next_t = torch.remainder(t_idx + 1, self.time_capacity)
        b_slot = torch.where(
            is_boundary,
            torch.remainder(bid, self.boundary_capacity),
            self._sink_slot,
        )

        obs = self.obs[t_idx, e_idx]
        ring_next_obs = self.obs[next_t, e_idx]
        b_next_obs = self.boundary_next_obs[b_slot]
        next_obs = torch.where(is_boundary.view(-1, 1, 1), b_next_obs, ring_next_obs)

        batch: Dict[str, torch.Tensor] = {
            "obs": obs,
            "next_obs": next_obs,
            "act_cont": self.act_cont[t_idx, e_idx],
            "reward": self.reward[t_idx, e_idx],
            "terminated": self.terminated[t_idx, e_idx].to(dtype=torch.float32),
            "truncated": self.truncated[t_idx, e_idx].to(dtype=torch.float32),
            "valid_mask": valid_mask,
        }

        if self.act_disc is not None:
            batch["act_disc"] = self.act_disc[t_idx, e_idx]

        if self.privileged is not None and self.boundary_next_priv is not None:
            priv = self.privileged[t_idx, e_idx]
            ring_next_priv = self.privileged[next_t, e_idx]
            b_next_priv = self.boundary_next_priv[b_slot]
            next_priv = torch.where(is_boundary.view(-1, 1), b_next_priv, ring_next_priv)
            batch["privileged"] = priv
            batch["next_privileged"] = next_priv

        return batch
