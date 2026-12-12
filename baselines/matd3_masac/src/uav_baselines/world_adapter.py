"""CPU adapter extracted from the user-provided V399R1 World bridge.

The learner package has no FastTD3/FlashSAC dependency. The existing UAV World
source is an explicit external prerequisite via --world-root. No GPU claim.
"""
from contextlib import nullcontext
import inspect
from typing import Any, Dict, Optional, Tuple
import torch

P_MIN_W=.025
P_MAX_W=.100
P_ACK_MAX_W=.100
ALIVE_OBS_INDEX=9
NUM_AGENTS_DEFAULT=6
DISC_DIM_DEFAULT=8


def resolve_device(name):
    device=torch.device(name)
    if device.type!='cpu':raise ValueError('This adapter is verified for CPU only')
    return device


class CPUWorldAdapter:

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str = "cpu",
        seed: int = 44,
        horizon: int = 1000,
        learned_ack_power_v392: bool = False,
        compact_obs: bool = True,
        strict_host_checks: bool = False,
        reward_mode: str = "zhang_oracle_v392",
    ) -> None:
        import warp as wp
        from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
        from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
        from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
        from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
        from scripts.gpu.one_hop_world_v365 import (
            hop_observation95_v365,
            make_one_hop_world_v365,
        )

        self.wp = wp
        self.device = resolve_device(str(device))
        self.num_envs = int(num_envs)
        self.num_agents = NUM_AGENTS_DEFAULT
        self.disc_dim = DISC_DIM_DEFAULT
        self.horizon = int(horizon)
        self.learned_ack_power_v392 = bool(learned_ack_power_v392)
        self.cont_dim = 5 if self.learned_ack_power_v392 else 4
        self.compact_obs = bool(compact_obs)
        self.strict_host_checks = bool(strict_host_checks)
        self.reward_mode = str(reward_mode)

        # Cached helper functions (zero per-step imports)
        self._hop_obs_fn = hop_observation95_v365
        self._compact_obs_fn = compact_peer_distance_v370
        self._gcs_gain_fn = gcs_information_gain_v387
        self._idle_baseline_fn = funded_idle_baseline_v386
        self._compose_reward_fn = compose_information_reward_v393

        # Cached signature checks (zero per-step inspect.signature calls)
        self._hop_obs_accepts_strict = "strict_host_checks" in inspect.signature(hop_observation95_v365).parameters

        if self.device.type == "cuda":
            # Warp 1.18 lazily initializes its CUDA runtime; converting the
            # Torch stream before wp.init() dereferences a None runtime.
            wp.init()
            torch.cuda.set_device(self.device)
            self._wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        else:
            self._wp_stream = None

        with self._warp_scope():
            self.world = make_one_hop_world_v365(
                envs=self.num_envs,
                seed=int(seed),
                device=str(self.device),
                hello_frame_bytes=82,
                neighbor82_v377=True,
                learned_ack_power_v392=self.learned_ack_power_v392,
                horizon=self.horizon,
            )

        self._step_accepts_strict = "strict" in inspect.signature(self.world.step_radio_power).parameters
        self._ack_accepts_strict = (
            hasattr(self.world, "set_ack_power_v392")
            and "strict" in inspect.signature(self.world.set_ack_power_v392).parameters
        )

        self._init_power_w = 0.1
        self.prior_hello = torch.full(
            (self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device
        )
        self.prior_data = torch.full(
            (self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device
        )
        self.prior_ack = (
            torch.full((self.num_envs, self.num_agents), self._init_power_w, dtype=torch.float32, device=self.device)
            if self.learned_ack_power_v392
            else None
        )
        self._obs_dim: Optional[int] = None
        self._prev_retry = wp.to_torch(self.world.network.data["stats_retry"]).clone().to(torch.float32)

    def _warp_scope(self):
        if self._wp_stream is None:
            return nullcontext()
        stream = self.wp.stream_from_torch(torch.cuda.current_stream(self.device))
        return self.wp.ScopedStream(stream, sync_enter=False, sync_exit=False)

    def _use_strict(self) -> bool:
        return bool(self.strict_host_checks)

    @staticmethod
    def _norm_to_watts(x: torch.Tensor, p_max: float = P_MAX_W) -> torch.Tensor:
        return P_MIN_W + (x.clamp(-1.0, 1.0) + 1.0) * (0.5 * (p_max - P_MIN_W))

    @torch.no_grad()
    def _read_alive_direct(self) -> torch.Tensor:
        """Read (E, N) bool alive mask directly from GPU buffers without calling _read_obs()."""
        net_data = self.world.network.data
        if "radio_alive" in net_data:
            return (self.wp.to_torch(net_data["radio_alive"])[:, : self.num_agents] != 0)
        bufs = self.world.buffers
        if "battery" in bufs:
            return (self.wp.to_torch(bufs["battery"])[:, : self.num_agents] > 0.0)
        return self._read_obs()[..., ALIVE_OBS_INDEX] > 0.5

    @torch.no_grad()
    def _read_obs(self) -> torch.Tensor:
        kwargs: Dict[str, Any] = {
            "max_power_w": P_MAX_W,
            "learner_device": str(self.device),
            "prior_ack": self.prior_ack,
        }
        if self._hop_obs_accepts_strict:
            kwargs["strict_host_checks"] = self._use_strict()
        obs = self._hop_obs_fn(self.world, self.prior_hello, self.prior_data, **kwargs)
        if self.compact_obs and obs.shape[-1] >= 95:
            obs = self._compact_obs_fn(obs, strict=self._use_strict())
        self._obs_dim = int(obs.shape[-1])
        return obs.contiguous()

    @property
    def obs_dim(self) -> int:
        if self._obs_dim is None:
            _ = self._read_obs()
        return int(self._obs_dim)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None and hasattr(self.world, "reset"):
            with self._warp_scope():
                self.world.reset()
        self.prior_hello.fill_(self._init_power_w)
        self.prior_data.fill_(self._init_power_w)
        if self.prior_ack is not None:
            self.prior_ack.fill_(self._init_power_w)
        self._prev_retry = self.wp.to_torch(self.world.network.data["stats_retry"]).clone().to(torch.float32)
        return self._read_obs()



    @torch.no_grad()
    def step(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        with self._warp_scope():
            return self._step_impl(cont_action, disc_action, auto_reset=auto_reset)

    @torch.no_grad()
    def _step_impl(
        self,
        cont_action: torch.Tensor,
        disc_action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        wp = self.wp
        strict = self._use_strict()

        # Direct device alive read (eliminates redundant _read_obs() call!)
        alive = self._read_alive_direct()

        exec_cont = cont_action.detach().to(device=self.device, dtype=torch.float32).contiguous()
        chosen_i32 = disc_action.detach().to(device=self.device, dtype=torch.int32).contiguous()

        h_w = torch.where(
            alive, self._norm_to_watts(exec_cont[..., 2], P_MAX_W), torch.full_like(self.prior_hello, P_MIN_W)
        )
        d_w = torch.where(
            alive, self._norm_to_watts(exec_cont[..., 3], P_MAX_W), torch.full_like(self.prior_data, P_MIN_W)
        )

        if self.learned_ack_power_v392 and self.prior_ack is not None:
            a_w = torch.where(
                alive,
                self._norm_to_watts(exec_cont[..., 4], P_ACK_MAX_W),
                torch.full_like(self.prior_ack, P_MIN_W),
            )
            if self._ack_accepts_strict:
                self.world.set_ack_power_v392(a_w.contiguous(), strict=strict)
            else:
                self.world.set_ack_power_v392(a_w.contiguous())
        else:
            a_w = None

        # True flight + radio energy is measured by the funded battery ledger.
        # The previous V395 report mislabeled radio-only joules as total energy.
        battery_pre_step = wp.to_torch(self.world.buffers["battery"])[:, :self.num_agents].to(torch.float32).clone()
        xy_wp = wp.from_torch(exec_cont[..., :2].contiguous())
        dst_wp = wp.from_torch(chosen_i32)

        if self._step_accepts_strict:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous(), strict=strict)
        else:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous())

        bufs = self.world.buffers
        net_data = self.world.network.data

        mission_reward = wp.to_torch(bufs["reward"]).to(dtype=torch.float32).clone()
        gain = self._gcs_gain_fn(self.world)
        radio_j = wp.to_torch(bufs["step_radio_energy_j"])[:, : self.num_agents].to(torch.float32).sum(-1)
        idle_exemption = self._idle_baseline_fn(
            self.world, alive, float(self.world.params.radio_idle_power_w_v345)
        )
        retry_now = wp.to_torch(net_data["stats_retry"]).to(torch.float32).clone()
        retry_delta = (retry_now - self._prev_retry).clamp_min(0.0)
        oracle_cognitive = wp.to_torch(bufs["v288_cognitive_bonus"]).to(torch.float32).clone()
        oracle_discovery = wp.to_torch(bufs["v288_discovery_bonus"]).to(torch.float32).clone()
        failed_t = wp.to_torch(bufs["failed"])

        reward = self._compose_reward_fn(
            mission=mission_reward,
            oracle_cognitive=oracle_cognitive,
            oracle_discovery=oracle_discovery,
            gcs_information_gain=gain,
            peer_information_gain=torch.zeros_like(gain),
            radio_energy_j=radio_j,
            mac_retry_timeouts=retry_delta,
            failed=failed_t,
            radio_idle_baseline_j=idle_exemption,
            mode=self.reward_mode,
            strict_idle_validation=strict,
        )
        terminated = wp.to_torch(bufs["terminated"]).to(dtype=torch.uint8).clone()
        truncated = wp.to_torch(bufs["truncated"]).to(dtype=torch.uint8).clone()
        done = wp.to_torch(bufs["done"]).to(dtype=torch.uint8).clone()
        overflow = wp.to_torch(net_data["overflow"]).to(dtype=torch.uint8).clone()

        # Pre-reset terminal telemetry captured on GPU (zero host syncs)
        gcs_offered = (
            wp.to_torch(net_data["pdr_gcs_offered"]).to(torch.float32).clone()
            if "pdr_gcs_offered" in net_data
            else torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        )
        gcs_received = (
            wp.to_torch(net_data["pdr_gcs_received"]).to(torch.float32).clone()
            if "pdr_gcs_received" in net_data
            else torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        )
        # Real, named mission metrics: never use belief mass U as age in seconds.
        # GCS coverage follows one_hop_episode_metrics_v383 (GCS TP / truth).
        true_targets = wp.to_torch(bufs["truth"]).to(torch.bool)
        known_true = wp.to_torch(bufs["gcs_tp"]).to(torch.bool)
        total_targets = true_targets.sum(dim=-1).to(torch.float32)
        cov_t = torch.where(
            total_targets > 0.0,
            (true_targets & known_true).sum(dim=-1).to(torch.float32) / total_targets.clamp_min(1.0),
            torch.zeros_like(total_targets),
        )
        # This is BLACKOUT freshness age (steps), *not* generic GCS AoI.
        aoi_t = wp.to_torch(bufs["blackout_aoi_steps"]).to(torch.float32).mean(dim=-1)
        battery_post_step = wp.to_torch(bufs["battery"])[:, :self.num_agents].to(torch.float32)
        total_energy_j = torch.clamp(battery_pre_step - battery_post_step, min=0.0).sum(dim=-1)
        # Simulator reports unsafe geometry flags, not an actual impact trace.
        # Pair physical proximity/obstacle flags are a *collision-risk proxy*.
        safety_bits = wp.to_torch(bufs["safety_reason"]).to(torch.int32)
        coll_t = ((safety_bits & 7) != 0).to(torch.float32)

        self.prior_hello.copy_(h_w)
        self.prior_data.copy_(d_w)
        if a_w is not None and self.prior_ack is not None:
            self.prior_ack.copy_(a_w)
        next_obs = self._read_obs()

        if auto_reset:
            if hasattr(self.world, "auto_reset_gpu"):
                self.world.auto_reset_gpu()
            else:
                self.world._reset_with_device_mask(bufs["done"])

            done_mask = done.bool().unsqueeze(-1)
            self._prev_retry = torch.where(done.bool(), torch.zeros_like(retry_now), retry_now)
            self.prior_hello = torch.where(
                done_mask, torch.full_like(self.prior_hello, self._init_power_w), self.prior_hello
            )
            self.prior_data = torch.where(
                done_mask, torch.full_like(self.prior_data, self._init_power_w), self.prior_data
            )
            if self.prior_ack is not None:
                self.prior_ack = torch.where(
                    done_mask, torch.full_like(self.prior_ack, self._init_power_w), self.prior_ack
                )
            if self.device.type == "cuda" or bool(done.detach().numpy().any()):
                reset_obs = self._read_obs()
            else:
                reset_obs = next_obs
        else:
            self._prev_retry = retry_now
            reset_obs = next_obs

        gcs_tx = ((chosen_i32 == (self.disc_dim - 1)) & alive).to(torch.float32).sum(dim=-1)
        info: Dict[str, torch.Tensor] = {
            "reset_obs": reset_obs,
            "alive_count": alive.to(torch.float32).sum(dim=-1),
            "gcs_tx_count": gcs_tx,
            "overflow": overflow,
            "aoi": aoi_t,
            "coverage": cov_t,
            "energy_j": total_energy_j,
            "radio_energy_j": radio_j,
            "avoidable_radio_j": torch.clamp(radio_j - idle_exemption, min=0.0),
            "collision": coll_t,
            "mac_retry_timeouts": retry_delta,
            "gcs_offered": gcs_offered,
            "gcs_received": gcs_received,
            "gcs_information_gain": gain,
            "reward_mission": mission_reward,
        }
        return next_obs, reward, terminated, truncated, done, info
