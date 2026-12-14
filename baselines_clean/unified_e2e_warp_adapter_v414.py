"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_warp_checkpoint_v414 import WarpCheckpointMixinV414
from baselines_clean.warp_torch_stream_scope_v414 import adapter_stream_scope_v414

class WarpOneHopZeroSyncAdapter(WarpCheckpointMixinV414):
    """Zero-copy, zero-sync Warp-CUDA <-> PyTorch DLPack adapter for ``OneHopWorldV365``.

    Fixes all Scout A & B bottlenecks:
      - ``strict_host_checks=False`` by default on CUDA (eliminates hidden ``bool(...).all()``).
      - Removes redundant ``obs_pre = self._read_obs()`` in ``_step_impl()`` by reading
        ``alive`` directly from device buffers (``radio_alive`` / ``battery``).
      - Caches all reflection (``inspect.signature``) and module imports in ``__init__``.
      - Supports ``auto_reset=False`` during vectorized terminal evaluation so per-episode
        PDR, AoI, coverage, energy, and collision counters stay intact until snapshot.
      - Implements ``state_dict()`` / ``load_state_dict()`` using ``world.export_state_dict()``
        (with fallback to ``one_hop_checkpoint_v383.world_arrays``) + adapter priors.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str = "cuda:0",
        seed: int = 44,
        horizon: int = 1000,
        learned_ack_power_v392: bool = True,
        compact_obs: bool = True,
        strict_host_checks: bool = False,
        reward_mode: str = "auto",
        obs_schema_v404: str = "v395_91d",
    ) -> None:
        import warp as wp
        # stream_from_torch may be the first Warp operation in a fresh process.
        # Explicit initialization is required before that interoperability call.
        wp.init()
        from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
        from scripts.gpu.compact_actor_obs_v404 import hop_observation91_compact_v404
        from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
        from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
        from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
        from scripts.gpu.one_hop_world_v365 import (
            hop_observation95_v365,
            make_one_hop_world_v365,
        )

        # Mirror GPUWorldV79Params strict seed policy before int(seed) casts.
        if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
            raise ValueError("Warp adapter seed must be int in [0, 2147483647]")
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
        self.reward_mode = ('gcs_c3_strict_v401' if reward_mode=='auto' else str(reward_mode))
        if obs_schema_v404 not in ("v395_91d", "v404_92d_xue_zhang"):
            raise ValueError("obs_schema_v404 must be a versioned 91D or 92D schema")
        if obs_schema_v404 == "v404_92d_xue_zhang" and (not compact_obs or not self.learned_ack_power_v392):
            raise ValueError("92D schema requires compact observations and learned ACK (3RF)")
        self.obs_schema_v404=obs_schema_v404

        # Cached helper functions (zero per-step imports)
        self._hop_obs_fn = hop_observation95_v365
        # D5-05: a direct sender-ID 5x6 kernel avoids computing peer-distance
        # wp.sqrt merely to discard it 1 ms later, plus the 85D clone.
        # CPU bit-exact parity with legacy compact(95D) is separately tested.
        self._hop_compact91_fn=hop_observation91_compact_v404
        self._compact_obs_fn = compact_peer_distance_v370
        self._gcs_gain_fn = gcs_information_gain_v387
        self._idle_baseline_fn = funded_idle_baseline_v386
        self._compose_reward_fn = compose_information_reward_v393

        # Cached signature checks (zero per-step inspect.signature calls)
        self._hop_obs_accepts_strict = "strict_host_checks" in inspect.signature(hop_observation95_v365).parameters

        # Reentrant Warp interop: nested helpers reuse the same Torch stream.
        self._warp_scope_depth = 0
        self._cached_torch_stream_ptr = 0
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            current_stream = torch.cuda.current_stream(self.device)
            self._cached_torch_stream_ptr = int(current_stream.cuda_stream)
            self._wp_stream = wp.stream_from_torch(current_stream)
        else:
            self._wp_stream = None

        with self._warp_scope():
            self.world = make_one_hop_world_v365(
                envs=self.num_envs,
                seed=int(seed),
                device=str(self.device),
                hello_frame_bytes=82,
                neighbor82_v377=True,
                c3_gates_cognition_v401=(self.reward_mode=='gcs_c3_strict_v401'),
                learned_ack_power_v392=self.learned_ack_power_v392,
                horizon=self.horizon,
            )
        if not self.world.params.coalesce_queued_app_ack_v388:
            raise ValueError('Canonical V418 adapter requires application ACK coalescing')

        # Versioned compact path reads direct decoded HELLO sender slots.
        # It never consumes legacy raw obs[514:549] sqrt-based peer sorting.
        self.world._v409_skip_discarded_peer_obs=bool(self.compact_obs and self.learned_ack_power_v392)
        self._step_accepts_strict = "strict" in inspect.signature(self.world.step_radio_power).parameters
        self._ack_accepts_strict = (
            hasattr(self.world, "set_ack_power_v392")
            and "strict" in inspect.signature(self.world.set_ack_power_v392).parameters
        )

        self._init_power_w = 0.1
        # Persistent mutable priors must never become Inference Tensors, even
        # when the adapter is constructed from @torch.inference_mode() eval.
        with torch.inference_mode(False), torch.no_grad():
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
            with self._warp_scope():
                self._prev_retry = wp.to_torch(self.world.network.data["stats_retry"]).to(torch.float32).clone()
        self._obs_dim: Optional[int] = None
        # World has already executed its authoritative seeded episode-one reset.
        self._fresh_from_init = True
        self._init_seed = int(seed)

    def _warp_scope(self):
        return adapter_stream_scope_v414(self)
    def _use_strict(self) -> bool:
        return bool(self.strict_host_checks)

    @staticmethod
    def _norm_to_watts(x: torch.Tensor, p_max: float = P_MAX_W) -> torch.Tensor:
        return P_MIN_W + (x.clamp(-1.0, 1.0) + 1.0) * (0.5 * (p_max - P_MIN_W))

    @torch.no_grad()
    def _read_alive_direct(self) -> torch.Tensor:
        """Read (E, N) bool alive mask directly from GPU buffers without calling _read_obs()."""
        with self._warp_scope():
            net_data = self.world.network.data
            if "radio_alive" in net_data:
                return (self.wp.to_torch(net_data["radio_alive"])[:, : self.num_agents] != 0)
            bufs = self.world.buffers
            if "battery" in bufs:
                return (self.wp.to_torch(bufs["battery"])[:, : self.num_agents] > 0.0)
            return self._read_obs()[..., ALIVE_OBS_INDEX] > 0.5

    @torch.no_grad()
    def _read_obs(self, only_reset_mask=None) -> torch.Tensor:
        with self._warp_scope():
            kwargs: Dict[str, Any] = {
                "max_power_w": P_MAX_W,
                "learner_device": str(self.device),
                "prior_ack": self.prior_ack,
            }
            if self._hop_obs_accepts_strict:
                kwargs["strict_host_checks"] = self._use_strict()
            if self.compact_obs and self.learned_ack_power_v392:
                # Canonical 91D/92D source, same values as old 96D->91D
                # conversion, no double 35D peer materialization.
                obs=self._hop_compact91_fn(self.world,self.prior_hello,self.prior_data,
                    prior_ack=self.prior_ack,learner_device=str(self.device),
                    max_power_w=P_MAX_W,strict_host_checks=self._use_strict(),
                    only_mask_u8=only_reset_mask)
            else:
                obs = self._hop_obs_fn(self.world, self.prior_hello, self.prior_data, **kwargs)
                if self.compact_obs and obs.shape[-1] >= 95:
                    obs = self._compact_obs_fn(obs, strict=self._use_strict())
            if self.obs_schema_v404 == "v404_92d_xue_zhang":
                # Opt-in Xue normalized blackout staleness and consistent
                # Zhang Eq26 relative orientation: SELF minus peer/GCS.
                # The immutable 91D actor receives NO sign/schema change.
                if obs.shape!=(self.num_envs,self.num_agents,91):
                    raise RuntimeError("Versioned Xue-Zhang 92D requires compact 91D input")
                obs=obs.clone()
                obs[...,7:9].neg_()  # GCS relative XY: self - GCS
                peer6=obs[...,47:77].reshape(self.num_envs,self.num_agents,5,6)
                peer6[...,:4].neg_()  # relative XY and velocity: self - peer
                stale=self.wp.to_torch(self.world.buffers['blackout_staleness_norm']).to(
                    device=self.device,dtype=torch.float32)
                alive=self._read_alive_direct()
                stale=torch.where(alive,stale,torch.zeros_like(stale)).clamp(0.,1.)
                # 92D ABI: blackout dwell is idx83; onehop_mask8 MUST remain
                # the trailing eight bits used by MATD3/MASAC and warmup.
                obs=torch.cat((obs[...,:-self.disc_dim],stale.unsqueeze(-1),
                               obs[...,-self.disc_dim:]),dim=-1)
            self._obs_dim = int(obs.shape[-1])
            return obs.contiguous()

    @property
    def obs_dim(self) -> int:
        if self._obs_dim is None:
            with self._warp_scope():
                _ = self._read_obs()
        return int(self._obs_dim)

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        # Validate before reuse_init so bool/float coercion cannot bypass it.
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**31 - 1):
            raise ValueError("Warp adapter reset seed must be int in [0, 2147483647]")
        with self._warp_scope():
            # Mission's seeded reset clears the entire seeded stream (not just
            # episode IDs), including PDR lifetime totals and scratch arrays.
            reuse_init = self._fresh_from_init and (seed is None or int(seed) == self._init_seed)
            self._fresh_from_init = False
            if not reuse_init:
                self.world.reset(seed=seed)
            with torch.inference_mode(False), torch.no_grad():
                self.prior_hello.fill_(self._init_power_w)
                self.prior_data.fill_(self._init_power_w)
                if self.prior_ack is not None:
                    self.prior_ack.fill_(self._init_power_w)
                self._prev_retry.copy_(
                    self.wp.to_torch(self.world.network.data["stats_retry"]).to(torch.float32)
                )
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
        self._fresh_from_init = False
        wp = self.wp
        strict = self._use_strict()

        # Direct device alive read (eliminates redundant _read_obs() call!)
        alive = self._read_alive_direct()

        exec_cont = cont_action.detach().to(device=self.device, dtype=torch.float32).contiguous()
        chosen_i32 = disc_action.detach().to(device=self.device, dtype=torch.int32).contiguous()

        # A dead UAV cannot execute commands. Ignore its unused policy slots
        # before whole-world validation, consistently with the RF heads below.
        exec_cont = torch.where(alive.unsqueeze(-1), exec_cont, torch.zeros_like(exec_cont))
        chosen_i32 = torch.where(alive, chosen_i32, torch.zeros_like(chosen_i32))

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
            # Do NOT mutate ACK separately before validating HELLO/DATA.
            # The world commits all three controls in one checked step below.
        else:
            a_w = None

        # True flight + radio energy is measured by the funded battery ledger.
        # The previous V395 report mislabeled radio-only joules as total energy.
        battery_pre_step = wp.to_torch(self.world.buffers["battery"])[:, :self.num_agents].to(torch.float32).clone()
        battery_comp_pre_step = wp.to_torch(self.world.buffers["battery_comp"])[:, :self.num_agents].to(torch.float32).clone()
        xy_wp = wp.from_torch(exec_cont[..., :2].contiguous())
        dst_wp = wp.from_torch(chosen_i32)

        if self._step_accepts_strict:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous(),
                ack_power_w=a_w.contiguous() if a_w is not None else None,strict=strict)
        else:
            self.world.step_radio_power(xy_wp, dst_wp, h_w.contiguous(), d_w.contiguous(),
                ack_power_w=a_w.contiguous() if a_w is not None else None)

        bufs = self.world.buffers
        net_data = self.world.network.data

        mission_reward = wp.to_torch(bufs["reward"]).to(dtype=torch.float32).clone()
        gain = (torch.zeros_like(mission_reward)
                if self.reward_mode == 'gcs_c3_strict_v401'
                else self._gcs_gain_fn(self.world,
                    freeze_confirmed_targets_v401=bool(self.world.params.zhang_once_per_cell_v387)))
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
            discovery_is_gcs_verified=bool(self.world.params.enforce_xue_blackout_c3_v395 and self.world.params.neighbor82_v377),
            cognition_is_gcs_verified=bool(self.world.params.c3_gates_cognition_v401),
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
        known_true = wp.to_torch(
            bufs["gcs_tp_active"] if self.world.params.enable_tp_unlatch
            else bufs["gcs_tp"]).to(torch.bool)
        total_targets = true_targets.sum(dim=-1).to(torch.float32)
        cov_t = torch.where(
            total_targets > 0.0,
            (true_targets & known_true).sum(dim=-1).to(torch.float32) / total_targets.clamp_min(1.0),
            torch.zeros_like(total_targets),
        )
        # D5-08: blackout staleness belongs only to ALIVE UAVs; dead UAVs
        # carry zero age in the kernel, and must not dilute the mean.
        # Keep the denominator as a separate KPI for undefined all-dead cases.
        alive_after=self._read_alive_direct()
        aoi_t,aoi_alive_count=mean_blackout_age_alive_v404(
            wp.to_torch(bufs["blackout_aoi_steps"])[:, :self.num_agents],
            alive_after)
        battery_post_step = wp.to_torch(bufs["battery"])[:, :self.num_agents].to(torch.float32)
        # Per-step geometry flags (not episode-latched safety_reason).
        # These are violation/risk proxies, not measured physical impact.
        step_kpi = compute_v395_step_kpis(
            pre_battery=battery_pre_step,
            post_battery=battery_post_step,
            pre_battery_comp=battery_comp_pre_step,
            post_battery_comp=wp.to_torch(bufs["battery_comp"])[:, :self.num_agents].to(torch.float32),
            retirement_writeoff=wp.to_torch(bufs["step_retired_writeoff_j"])[:, :self.num_agents].to(torch.float32),
            violations=wp.to_torch(bufs["zhang_violations"]).to(torch.int32),
            alive_after=alive_after,
        )

        with torch.inference_mode(False), torch.no_grad():
            # Controls may be rejected or the world already terminal. Observe
            # committed radio settings, never an unvalidated action request.
            self.prior_hello.copy_(wp.to_torch(net_data["hello_power_setting"])[:, :self.num_agents])
            self.prior_data.copy_(wp.to_torch(net_data["data_power_setting"])[:, :self.num_agents])
            if a_w is not None and self.prior_ack is not None:
                self.prior_ack.copy_(wp.to_torch(net_data["ack_power_setting_v392"])[:, :self.num_agents])
        next_obs = self._read_obs()

        if auto_reset:
            if hasattr(self.world, "auto_reset_gpu"):
                self.world.auto_reset_gpu()
            else:
                self.world._reset_with_device_mask(bufs["done"])

            done_mask = done.bool().unsqueeze(-1)
            with torch.inference_mode(False), torch.no_grad():
                # Update stable normal tensors in place; torch.where under
                # InferenceMode would poison the persistent adapter state.
                self._prev_retry.copy_(retry_now)
                self._prev_retry.masked_fill_(done.bool(), 0.0)
                self.prior_hello.masked_fill_(done_mask, self._init_power_w)
                self.prior_data.masked_fill_(done_mask, self._init_power_w)
                if self.prior_ack is not None:
                    self.prior_ack.masked_fill_(done_mask, self._init_power_w)
            # CPU can skip the expensive full-batch observation materialization
            # if no env reset. CUDA stays sync-free: never call done.any().item().
            if self.device.type == 'cpu' and not bool(done.any()):
                reset_obs = next_obs
            elif self.compact_obs and self.learned_ack_power_v392 and self.world.logmf==self.world.logme:
                # The pre-reset clone is the authoritative eligibility mask;
                # world.auto_reset_gpu already cleared the live Warp done buffer.
                # Only reset lanes execute costly DS/obstacle/peer/mask kernels.
                reset_mask_wp = wp.from_torch(done.contiguous())
                refreshed=self._read_obs(only_reset_mask=reset_mask_wp)
                reset_obs=torch.where(done_mask.unsqueeze(-1),refreshed,next_obs)
            else:
                reset_obs = self._read_obs()
        else:
            with torch.inference_mode(False), torch.no_grad():
                self._prev_retry.copy_(retry_now)
            reset_obs = next_obs

        gcs_tx = ((chosen_i32 == (self.disc_dim - 1)) & alive).to(torch.float32).sum(dim=-1)
        info: Dict[str, torch.Tensor] = {
            "reset_obs": reset_obs,
            "alive_count": step_kpi["alive_count"],
            "alive_count_pre_step":alive.to(torch.float32).sum(-1),
            "alive_count_post_step":step_kpi["alive_count"],
            "gcs_tx_count": gcs_tx,
            "overflow": overflow,
            "aoi": aoi_t,
            "aoi_valid_uavs": aoi_alive_count,
            "aoi_scope": "mean_blackout_age_steps_alive_uavs_only",
            "coverage": cov_t,
            "energy_j": step_kpi["energy_j"],
            "battery_delta_j": step_kpi["battery_delta_j"],
            "retirement_writeoff_j": step_kpi["retirement_writeoff_j"],
            "out_of_bounds": step_kpi["out_of_bounds"],
            "radio_energy_j": radio_j,
            "funded_radio_j": radio_j,
            "reward_mode": self.reward_mode,
            "avoidable_radio_j": torch.clamp(radio_j - idle_exemption, min=0.0),
            "collision": step_kpi["collision"],
            "collision_uav_events":step_kpi["collision_uav_events"],
            "oob_uav_events":step_kpi["oob_uav_events"],
            "mac_retry_timeouts": retry_delta,
            "gcs_offered": gcs_offered,
            "gcs_received": gcs_received,
            "gcs_information_gain": gain,
            "reward_mission": mission_reward,
        }
        return next_obs, reward, terminated, truncated, done, info
