"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *

class SyntheticNeighbor82Env:
    """Vectorized GPU/CPU Neighbor82-compatible environment with full metrics & state_dict.

    Tracks synthetic AoI, coverage, energy, collision, and matured GCS PDR (with a
    3-step delivery latency queue) so ``--self-test`` exercises the exact same
    terminal evaluation and exact-resume pathways as the Warp Neighbor82 world.
    """

    def __init__(
        self,
        num_envs: int,
        num_agents: int = NUM_AGENTS_DEFAULT,
        obs_dim: int = 90,
        cont_dim: int = 4,
        disc_dim: int = DISC_DIM_DEFAULT,
        horizon: int = 200,
        device: torch.device | str = "cpu",
        seed: int = 44,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.cont_dim = int(cont_dim)
        self.disc_dim = int(disc_dim)
        self.horizon = int(horizon)
        self.device = torch.device(device)

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))

        self._pos = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._vel = torch.zeros((self.num_envs, self.num_agents, 2), dtype=torch.float32, device=self.device)
        self._battery = torch.ones((self.num_envs, self.num_agents), dtype=torch.float32, device=self.device)
        self._step_count = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self._obs_buf = torch.zeros(
            (self.num_envs, self.num_agents, self.obs_dim), dtype=torch.float32, device=self.device
        )
        self._overflow = torch.zeros((self.num_envs,), dtype=torch.uint8, device=self.device)

        # Synthetic mission metrics (AoI, coverage, energy, collisions, matured GCS PDR)
        self._aoi = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._coverage = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._cum_energy = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._cum_collisions = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._gcs_offered = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._gcs_received = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._inflight_q = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None:
            self._gen.manual_seed(int(seed))
        self._pos.uniform_(-0.8, 0.8, generator=self._gen)
        self._vel.zero_()
        self._battery.fill_(1.0)
        self._step_count.zero_()
        self._overflow.zero_()
        self._aoi.fill_(1.0)
        self._coverage.zero_()
        self._cum_energy.zero_()
        self._cum_collisions.zero_()
        self._gcs_offered.zero_()
        self._gcs_received.zero_()
        self._inflight_q.zero_()
        return self._build_obs()

    @torch.no_grad()
    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema": "V395_SYNTH_ENV_STATE",
            "dims": (self.num_envs, self.num_agents, self.obs_dim, self.cont_dim, self.disc_dim, self.horizon),
            "pos": self._pos.detach().cpu().clone(),
            "vel": self._vel.detach().cpu().clone(),
            "battery": self._battery.detach().cpu().clone(),
            "step_count": self._step_count.detach().cpu().clone(),
            "overflow": self._overflow.detach().cpu().clone(),
            "aoi": self._aoi.detach().cpu().clone(),
            "coverage": self._coverage.detach().cpu().clone(),
            "cum_energy": self._cum_energy.detach().cpu().clone(),
            "cum_collisions": self._cum_collisions.detach().cpu().clone(),
            "gcs_offered": self._gcs_offered.detach().cpu().clone(),
            "gcs_received": self._gcs_received.detach().cpu().clone(),
            "inflight_q": self._inflight_q.detach().cpu().clone(),
            "gen_state": self._gen.get_state().cpu().clone(),
        }

    def validate_state_dict(self,state):
        from baselines_clean.checkpoint_preflight_v416 import validate_synthetic_state_v416
        validate_synthetic_state_v416(self,state)

    @torch.no_grad()
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.validate_state_dict(state)
        expected_dims = (
            self.num_envs,
            self.num_agents,
            self.obs_dim,
            self.cont_dim,
            self.disc_dim,
            self.horizon,
        )
        if state.get("schema") != "V395_SYNTH_ENV_STATE" or tuple(state.get("dims", ())) != expected_dims:
            raise ValueError("SyntheticNeighbor82Env checkpoint schema/dims mismatch.")
        self._pos.copy_(state["pos"].to(self.device))
        self._vel.copy_(state["vel"].to(self.device))
        self._battery.copy_(state["battery"].to(self.device))
        self._step_count.copy_(state["step_count"].to(self.device))
        self._overflow.copy_(state["overflow"].to(self.device))
        self._aoi.copy_(state["aoi"].to(self.device))
        self._coverage.copy_(state["coverage"].to(self.device))
        self._cum_energy.copy_(state["cum_energy"].to(self.device))
        self._cum_collisions.copy_(state["cum_collisions"].to(self.device))
        self._gcs_offered.copy_(state["gcs_offered"].to(self.device))
        self._gcs_received.copy_(state["gcs_received"].to(self.device))
        self._inflight_q.copy_(state["inflight_q"].to(self.device))
        gen_state = state["gen_state"]
        self._gen.set_state(gen_state.to(self.device) if self.device.type == "cuda" else gen_state.cpu())

    @torch.no_grad()
    def _build_obs(self) -> torch.Tensor:
        obs = self._obs_buf
        obs.zero_()
        alive = (self._battery > 0.0).to(torch.float32)

        obs[..., 0:2] = self._pos
        obs[..., 2:4] = self._vel
        obs[..., 4] = self._battery
        obs[..., 5] = (self._step_count.to(torch.float32) / float(max(1, self.horizon))).unsqueeze(-1)
        obs[..., ALIVE_OBS_INDEX] = alive

        mask = torch.zeros((self.num_envs, self.num_agents, self.disc_dim), dtype=torch.float32, device=self.device)
        mask[..., 0] = 1.0
        dist_sq = (self._pos.unsqueeze(2) - self._pos.unsqueeze(1)).square().sum(dim=-1)
        peer_ok = (dist_sq < 1.2) & (self._battery.unsqueeze(1) > 0.0)
        eye = torch.eye(self.num_agents, dtype=torch.bool, device=self.device).unsqueeze(0)
        peer_ok = peer_ok & (~eye) & (self._battery.unsqueeze(2) > 0.0)
        if self.disc_dim >= self.num_agents + 1:
            mask[..., 1 : self.num_agents + 1] = peer_ok.to(torch.float32)
        if self.disc_dim >= self.num_agents + 2:
            gcs_dist_sq = self._pos.square().sum(dim=-1)
            gcs_ok = (gcs_dist_sq < 1.0) & (self._battery > 0.0)
            mask[..., self.num_agents + 1] = gcs_ok.to(torch.float32)

        obs[..., -self.disc_dim :] = mask
        return obs.clone()

    @torch.no_grad()
    def step(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Branchless, zero-sync step with optional auto-reset (disabled during terminal eval)."""
        alive = self._battery > 0.0
        alive_f = alive.to(torch.float32)

        xy = cont_action[..., :2]
        xy_norm = torch.linalg.vector_norm(xy, dim=-1, keepdim=True).clamp_min(1.0)
        xy_proj = (xy / xy_norm) * alive_f.unsqueeze(-1)

        self._vel.mul_(0.85).add_(xy_proj, alpha=0.15)
        self._pos.add_(self._vel, alpha=0.10).clamp_(-1.0, 1.0)

        rf_norm = (cont_action[..., 2:].clamp(-1.0, 1.0) + 1.0) * 0.5
        rf_drain = rf_norm.mean(dim=-1) * 0.0025 if self.cont_dim > 2 else torch.zeros_like(alive_f)
        motion_drain = xy_proj.square().sum(dim=-1) * 0.002 + 0.001
        step_energy = ((motion_drain + rf_drain) * alive_f).sum(dim=-1)
        self._battery.sub_((motion_drain + rf_drain) * alive_f).clamp_(min=0.0)
        self._step_count.add_(1)

        # Pairwise collision check (distance < 0.05)
        dist_sq = (self._pos.unsqueeze(2) - self._pos.unsqueeze(1)).square().sum(dim=-1)
        eye = torch.eye(self.num_agents, dtype=torch.bool, device=self.device).unsqueeze(0)
        both_alive = alive.unsqueeze(2) & alive.unsqueeze(1) & (~eye)
        step_coll = ((dist_sq < 0.0025) & both_alive).any(dim=-1).any(dim=-1).to(torch.float32)

        # GCS offer & delayed delivery queue (simulates TTL maturation)
        gcs_in_range = (self._pos.square().sum(dim=-1) < 1.0) & alive
        gcs_tx = ((disc_action == (self.disc_dim - 1)) & alive).to(torch.float32)
        gcs_valid_tx = ((disc_action == (self.disc_dim - 1)) & gcs_in_range).to(torch.float32)
        peer_tx = (((disc_action >= 1) & (disc_action <= self.num_agents)) & alive).to(torch.float32)

        step_offered = gcs_tx.sum(dim=-1)
        matured_rx = self._inflight_q[:, 0].clone()
        self._inflight_q[:, :-1] = self._inflight_q[:, 1:].clone()
        self._inflight_q[:, -1] = gcs_valid_tx.sum(dim=-1)

        self._gcs_offered.add_(step_offered)
        self._gcs_received.add_(matured_rx)
        self._cum_energy.add_(step_energy)
        self._cum_collisions.add_(step_coll)

        proximity = (1.0 - self._pos.square().sum(dim=-1).sqrt().clamp(max=1.0)) * alive_f
        step_cov = proximity.mean(dim=-1)
        self._coverage = torch.maximum(self._coverage, step_cov)
        self._aoi = torch.where(matured_rx > 0.0, torch.ones_like(self._aoi), self._aoi + 1.0)

        reward = (
            0.25 * step_cov
            + 0.35 * gcs_valid_tx.mean(dim=-1)
            + 0.10 * peer_tx.mean(dim=-1)
            - 0.05 * (motion_drain + rf_drain).mean(dim=-1)
            - 0.10 * step_coll
        ).to(torch.float32)

        terminated_b = (self._battery <= 0.0).all(dim=-1)
        truncated_b = (self._step_count >= self.horizon) & (~terminated_b)
        done_b = terminated_b | truncated_b

        next_obs = self._build_obs()

        # Snapshot pre-reset terminal metrics BEFORE any auto-reset wipes them!
        term_pdr_offered = self._gcs_offered.clone()
        term_pdr_received = self._gcs_received.clone()
        term_aoi = self._aoi.clone()
        term_coverage = self._coverage.clone()
        term_energy = self._cum_energy.clone()
        term_collisions = self._cum_collisions.clone()
        alive_post_count = (self._battery > 0.0).to(torch.float32).sum(dim=-1)

        if auto_reset:
            done_2d = done_b.view(self.num_envs, 1, 1)
            done_1d = done_b.view(self.num_envs, 1)
            fresh_pos = torch.empty_like(self._pos).uniform_(-0.8, 0.8, generator=self._gen)
            self._pos = torch.where(done_2d, fresh_pos, self._pos)
            self._vel = torch.where(done_2d, torch.zeros_like(self._vel), self._vel)
            self._battery = torch.where(done_1d, torch.ones_like(self._battery), self._battery)
            self._step_count = torch.where(done_b, torch.zeros_like(self._step_count), self._step_count)
            self._aoi = torch.where(done_b, torch.ones_like(self._aoi), self._aoi)
            self._coverage = torch.where(done_b, torch.zeros_like(self._coverage), self._coverage)
            self._cum_energy = torch.where(done_b, torch.zeros_like(self._cum_energy), self._cum_energy)
            self._cum_collisions = torch.where(done_b, torch.zeros_like(self._cum_collisions), self._cum_collisions)
            self._gcs_offered = torch.where(done_b, torch.zeros_like(self._gcs_offered), self._gcs_offered)
            self._gcs_received = torch.where(done_b, torch.zeros_like(self._gcs_received), self._gcs_received)
            self._inflight_q = torch.where(done_1d, torch.zeros_like(self._inflight_q), self._inflight_q)
            reset_obs = self._build_obs()
        else:
            reset_obs = next_obs

        info: Dict[str, torch.Tensor] = {
            "reset_obs": reset_obs,
            "alive_count": alive_post_count,
            "gcs_tx_count": step_offered,
            "overflow": self._overflow,
            "aoi": term_aoi,
            "coverage": term_coverage,
            "energy_j": step_energy,
            "cum_energy_j": term_energy,
            "collision": step_coll,
            "cum_collisions": term_collisions,
            "gcs_offered": term_pdr_offered,
            "gcs_received": term_pdr_received,
        }
        return (
            next_obs,
            reward,
            terminated_b.to(torch.uint8),
            truncated_b.to(torch.uint8),
            done_b.to(torch.uint8),
            info,
        )
