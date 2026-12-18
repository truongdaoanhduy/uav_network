"""V79 GPU-vectorized Warp UAV Mission Runtime (YAML-synchronized, masked selective reset).

Resolves V78 P0/P1 defects while keeping `mission_v78.py` untouched for V78 test compatibility:
- `GPUWorldV79Params.from_yaml()` eliminates YAML <-> runtime mismatch (`12.0 dB` vs `20.0 dB`).
- Selective `reset(done)` / `auto_reset_gpu()` uses `step_v67_masked` so non-reset worlds never
  experience +0.6s radio clock drift.
- Separates `terminated` and `truncated` so learners never zero Bellman bootstrap at horizon.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Optional

import numpy as np

from zhang_xue.communication.common import scale_canonical_geometry
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import HAS_WARP, wp


@dataclass
class GPUWorldV79Params:
    envs: int = 4
    device: str = "cpu"
    seed: int = 44
    queue_capacity: int = 64
    data_frame_profile: str = "v300_legacy"  # V302 opt-in UavNetSim-derived 232us base
    packet_entries_per_frame: int = 62  # V302 opt-in 1..62 bounded DS packet-size ablation
    e2e_window_per_destination: int = 1  # V305 opt-in W=1,2,4 per destination
    overlap_weighted_sinr_optin: bool = False  # V307 validation only; baseline unchanged
    decouple_wait_ack: bool = False  # V307 validation only; baseline unchanged
    pdr_cohort_v308_optin: bool = False  # V308 dedicated GCS cohort ring, legacy stays unchanged
    upstream_hello_jitter: bool = False  # V309 opt-in: upstream per-HELLO 1..2ms jitter
    routing_profile: str = "legacy"  # V312 opt-in: legacy, greedy, dsdv
    source_multichannel: bool = False  # V323 UavNetSim 1/6/11; off for old frozen V313
    gcs_rf_antenna_height_m: float = 0.0  # height ABOVE logic GCS, baseline0; trial1.5m
    obstacle_model: str = "multi_obstacle"
    per_building_loss_db: float = 12.0
    noise_power_w: float = 4.38957709293155e-13
    tx_power_w: float = 0.1
    cca_threshold_dbm: float = -82.0
    snr_threshold_db: float = 6.0
    horizon: int = 900
    # Opt-in V230 scenario, old V157 defaults unchanged.
    num_targets: int = 15
    random_geometry: bool = False
    scene_v240: bool = False
    gcs_target_exclusion_m: float = 0.0
    randomize_sizes: bool = False
    rectangular_buildings: bool = False  # V234 explicit opt-in
    rect_building_height_m: float = 75.0
    blackout_shape_id: int = 0  # 0 Manhattan, 1 circle/radius grid cells, 2 circle/radius metres
    blackout_radius_min_m: int = 60
    blackout_radius_max_m: int = 110
    uav_initialization_id: int = 0  # 0 legacy fixed; 1 random quarter-disk around GCS
    launch_radius_m: float = 200.0
    num_buildings: int = 5
    num_blackouts: int = 2
    gcs_x_m: float = 50.0
    gcs_y_m: float = 50.0
    gcs_z_m: float = 15.0
    max_events: int = 4096
    uav_alt_m: float = 50.0
    fov_radius_m: float = 50.0  # derived once from nadir angle for V267; old kernels use 50m
    v_max_mps: float = 15.0
    a_max_mps2: float = 5.0
    uav_safe_distance_m: float = 50.0
    energy_full_step_preflight: bool = False
    pa_static_w: float = 0.5
    pa_slope: float = 5.0
    e_max_j: float = 180000.0
    pd: float = 0.85
    pf: float = 0.03
    ds_mf: float = 0.80
    ds_me: float = 0.80
    ds_aoi_eta: float = 0.02
    static_raw_count: bool = False
    # V364: explicit opt-in; frozen V79/V288 worlds keep prior SUM semantics.
    # Only the real V345 production factory turns on Zhang Eq.(16) MAX.
    zhang_max_fusion_v364: bool = False
    sensor_revisit_cooldown_steps: int = 0  # optional DS sensitivity, 0 preserves canonical
    obs_schema_v2: bool = False
    emit_pooled_observation: bool = True  # V282 opt-out only for Zhang local55; DS ledger unchanged
    # V103 DS-only: Bayesian log-odds backend removed from active Warp runtime.
    shared_coverage_reward: bool = False
    exploration_reward_mode: str = "ds_ignorance"
    confirm_th: float = 0.95
    ds_uncertainty_ceiling: float = 1.0
    blackout_theta_f_s: float = 30.0
    w_blackout_aoi_v395: float = 0.0
    r_tp: float = 25.0
    r_fp: float = 12.5
    fp_hold: float = 0.10
    enable_fp_unlatch: bool = True
    enable_tp_unlatch: bool = False  # legacy no-op schema parity; gcs_tp reward latch never resets
    safety_failure_penalty: float = 100.0
    w_aoi: float = 6.0
    w_loc_team: float = 0.50
    w_blocked_motion: float = 0.20
    lambda_b: float = 0.0
    continuous_aoi_penalty_w: float = 0.0
    t_ref_s: float = 60.0
    enable_peer: bool = True
    enable_data_mule: bool = True
    decentralized_peer_select: bool = True
    enable_strongest_capture: bool = False  # V165 opt-in; never change frozen V157 YAML
    dsdv_app_ack_priority_v388: bool = False
    coalesce_queued_app_ack_v388: bool = False
    cw_inclusive_upper: int = 1  # 0 = upstream UavNetSim [0,CW-1]; 1 = frozen V296 [0,CW]

    def validate(self) -> None:
        from zhang_xue.gpu.mission_v79_parameters import validate_v79_params
        validate_v79_params(self)

    @classmethod
    def from_scenario(cls, scenario, *, envs: int = 4, device: str = "cpu", seed: int = 44, **overrides) -> "GPUWorldV79Params":
        from zhang_xue.gpu.mission_v79_parameters import from_scenario_v79
        return from_scenario_v79(cls, scenario, envs=envs, device=device, seed=seed, **overrides)

    @classmethod
    def from_yaml(
        cls, path: str | Path, *, envs: int = 4, device: str = "cpu", seed: int = 44,
        scenario_overrides: tuple[str, ...] = (), **overrides,
    ) -> "GPUWorldV79Params":
        scenario = load_scenario(path, overrides=scenario_overrides)
        return cls.from_scenario(scenario, envs=envs, device=device, seed=seed, **overrides)


class WarpParallelMissionV79:
    """V79 GPU-vectorized independent UAV worlds with masked selective reset & YAML parity."""

    def __init__(self, params: GPUWorldV79Params):
        if not HAS_WARP:
            raise RuntimeError("Requires NVIDIA Warp")
        params.validate()
        self.params = params
        self.device = params.device
        self.envs = params.envs
        self.cca_w = 1e-3 * math.pow(10.0, params.cca_threshold_dbm / 10.0)
        self.snr_lin = math.pow(10.0, params.snr_threshold_db / 10.0)
        self.pa_static_w = float(params.pa_static_w)
        self.pa_slope = float(params.pa_slope)
        self.pa_dc_w = self.pa_static_w + self.pa_slope * params.tx_power_w
        self.network = WarpCompressedRadioNetworkV67(
            params.envs, num_uavs=6, grid_w=20, device=params.device, seed=params.seed,
            q_cap=params.queue_capacity, enable_peer=params.enable_peer,
            enable_data_mule=params.enable_data_mule,
            decentralized_peer_select=params.decentralized_peer_select,
            aoi_ewma=(not params.static_raw_count), aoi_eta=params.ds_aoi_eta,
            # V369 explicit DSDV90 opt-in decouples 95D actor adapter
            # from 20B radio telemetry at FIRST network initialization.
            # Prevents an extra reset/episode-ID change in paired trials.
            enable_peer_telemetry=(
                params.obs_schema_v2 and not getattr(params,'hello90_only_v369',False)),
            enable_strongest_capture=params.enable_strongest_capture,
            cw_inclusive_upper=params.cw_inclusive_upper,
            data_frame_profile=params.data_frame_profile,
            k_entries=params.packet_entries_per_frame,
            window_per_destination=params.e2e_window_per_destination,
            overlap_weighted_sinr_optin=params.overlap_weighted_sinr_optin,
            decouple_wait_ack=params.decouple_wait_ack,
            upstream_hello_jitter=params.upstream_hello_jitter,
            routing_profile=params.routing_profile,
            source_multichannel=params.source_multichannel,
            neighbor82_v377=bool(getattr(params,'neighbor82_v377',False)),
            dsdv_app_ack_priority_v388=params.dsdv_app_ack_priority_v388,
            coalesce_queued_app_ack_v388=params.coalesce_queued_app_ack_v388,
            initial_reset=False,  # V399-D1-03: world.reset() below is authoritative
            pdr_cohort_v308_optin=(params.pdr_cohort_v308_optin or params.routing_profile != "legacy"),
        )
        self.network.dims.tx_power_w = float(params.tx_power_w)
        self.network.dims.gcs_hello_tx_power_w = float(getattr(params,'gcs_hello_power_w_v373',params.tx_power_w))
        self.network.dims.pa_slope = self.pa_slope
        if params.routing_profile != "legacy":
            self.network.dims.enable_pdr_audit = 1
        specs = {
            "positions": ((params.envs, 7, 3), wp.float32),
            "rf_positions": ((params.envs, 7, 3), wp.float32),  # radio coordinates, GCS antenna separated
            "velocities": ((params.envs, 6, 2), wp.float32),
            "candidates": ((params.envs, 6, 2), wp.float32),
            "v_safe": ((params.envs, 6, 2), wp.float32),
            "pos_xy": ((params.envs, 6, 2), wp.float32),
            "battery": ((params.envs, 6), wp.float32),
            "battery_comp": ((params.envs, 6), wp.float32),
            "truth": ((params.envs, 400), wp.uint8),
            "team_u_prev": ((params.envs, 400), wp.float32),
            "gcs_tp": ((params.envs, 400), wp.uint8),
            "gcs_tp_active": ((params.envs, 400), wp.uint8),
            "gcs_tp_drops": ((params.envs,), wp.int32),
            "gcs_fp": ((params.envs, 400), wp.uint8),
            "gcs_fp_ever": ((params.envs, 400), wp.uint8),
            "episode_step": ((params.envs,), wp.int32),
            "episode_id": ((params.envs,), wp.int32),
            "terminated": ((params.envs,), wp.uint8),
            "truncated": ((params.envs,), wp.uint8),
            "done": ((params.envs,), wp.uint8),
            "step_blocked": ((params.envs,), wp.uint8),
            "post_step_blocked": ((params.envs,), wp.uint8),
            "warmup_mask": ((params.envs,), wp.uint8),
            "v215_disk_penalty": ((params.envs,), wp.float32),
            "termination_reason": ((params.envs,), wp.uint8),  # valid after step, before auto_reset_gpu
            "failed": ((params.envs,), wp.uint8),
            "safety_reason": ((params.envs,), wp.uint8),
            "unsafe_mask": ((params.envs, 6), wp.uint8),
            "reward": ((params.envs,), wp.float32),
            "geometry_error": ((params.envs,), wp.uint8),
            "launch_xy": ((params.envs, 6, 2), wp.float32),
            "target_legal_mask": ((params.envs, 400), wp.uint8),
            "target_reservoir": ((params.envs, params.num_targets), wp.int32),
            "reward_components": ((params.envs, 8), wp.float32),
            "intervention": ((params.envs,), wp.float32),
            "obs": ((params.envs, 6, 514 + (35 if params.obs_schema_v2 else 0)), wp.float32),
            "mask": ((params.envs, 6, 3), wp.uint8),
            "blackout_aoi_steps": ((params.envs,6),wp.int32),
            "blackout_staleness_norm": ((params.envs,6),wp.float32),
        }
        self.buffers = {k: wp.zeros(sh, dtype=dt, device=params.device) for k, (sh, dt) in specs.items()}
        buildings, blackouts, blackout_r = scale_canonical_geometry(1000.0, 20)
        if params.random_geometry:
            buildings = [(0.0, 0.0, 45.0, 75.0)] * params.num_buildings
            blackouts = [(0, 0)] * params.num_blackouts
        self.buildings, self.blackouts, self.blackout_r = buildings, blackouts, blackout_r
        # Flat world-major geometry; world e uses [e * stride, e * stride + count).
        self.b_stride = params.num_buildings if params.random_geometry else 0
        self.bo_stride = params.num_blackouts if params.random_geometry else 0
        if params.random_geometry:
            shape = (self.envs * params.num_buildings, 4)
            if params.rect_building_height_m != 75.0:
                # The procedural generator writes only XY dimensions; the
                # fixed fifth (roof-height) column persists through every reset.
                flat = np.zeros((shape[0], 5), dtype=np.float32)
                flat[:, 4] = params.rect_building_height_m
                self.build_wp = wp.array(flat, dtype=wp.float32, device=params.device)
            else:
                self.build_wp = wp.zeros(shape, dtype=wp.float32, device=params.device)
            self.blackout_wp = wp.zeros((self.envs * params.num_blackouts, 3), dtype=wp.int32, device=params.device)
        else:
            self.build_wp = wp.array(np.asarray(buildings, dtype=np.float32), dtype=wp.float32, device=params.device)
            self.blackout_wp = wp.array(np.asarray(blackouts, dtype=np.int32), dtype=wp.int32, device=params.device)
        legal = ([cid for cid in range(400)] if params.random_geometry else [
            cid for cid in range(400)
            if all((((cid % 20 + 0.5) * 50.0 - b[0]) ** 2 + ((cid // 20 + 0.5) * 50.0 - b[1]) ** 2) > b[2] ** 2
                   for b in buildings)
        ])
        self.legal = wp.array(np.asarray(legal, dtype=np.int32), dtype=wp.int32, device=params.device)
        self.obstacle_model_id = ("binary_nlos", "multi_obstacle", "rf_opaque", "rooftop_knife_edge", "uavnetsim_a2a").index(params.obstacle_model)
        self.logmf = math.log1p(-params.ds_mf)
        self.logme = math.log1p(-params.ds_me)
        self._configure_before_initial_reset()
        self.reset()

    def _configure_before_initial_reset(self) -> None:
        """Cooperative pre-reset hook: every subclass must finish radio/buffers before warmup."""
        pass

    def _launch(self, kernel, dim, inputs):
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def _reset_with_device_mask(self, done_wp):
        from zhang_xue.gpu.gcs_ds_cache_v407 import reset_ds_cache_state_v412
        reset_ds_cache_state_v412(self,done_wp)
        from zhang_xue.gpu.mission_v79_reset_helper_v399 import reset_with_device_mask_v399
        return reset_with_device_mask_v399(self,done_wp)
    def _clear_seeded_stream_lifetime_v398(self) -> None:
        """Start an explicit seeded run without carrying lifetime metrics/scratch.

        Kernel-local seed and episode counters alone are insufficient: the
        preceding episode would otherwise be rolled into v313 totals by
        reset_world_v67 after the next explicit reset(seed).
        """
        for key in ("episode_id", "step_radio_req_j", "step_listen_req_j"):
            arr = self.buffers.get(key)
            if isinstance(arr, wp.array):
                arr.zero_()
        dest = getattr(self.network, "_dest_buf", None)
        if isinstance(dest, wp.array):
            dest.zero_()
        # V399-D1-13: optional V330 dynamic PHY owns cache arrays outside
        # world.buffers. A seeded stream restart must invalidate all of them.
        for attr in ('_v330_last_sample_us','_v330_last_episode'):
            a=getattr(self,attr,None)
            if isinstance(a,wp.array):
                a.fill_(-1)
        for attr in ('_v330_last_tx','_v330_last_rx','_v330_events_start','_v330_scratch_gain'):
            a=getattr(self,attr,None)
            if isinstance(a,wp.array):
                a.zero_()
        for key, arr in self.network.data.items():
            if not isinstance(arr, wp.array):
                continue
            if key in ("episode", "now", "mission_epoch_us") or key.startswith(
                ("v313_", "v329_", "v383_", "stats_")
            ):
                arr.zero_()
        for _sc in ('_v404_sender_compact6_scratch','_zhang_local_ds_scratch_v280','_zhang_obstacle3_v332_scratch'):
            if hasattr(self, _sc): delattr(self, _sc)

    def reset(self, done: Optional[np.ndarray] = None, *, seed: int | None = None):
        if seed is not None:
            if done is not None:
                raise ValueError("reset(seed=...) requires full reset, not a partial done mask")
            if type(seed) is not int or not 0 <= seed <= 2**31-1:
                raise ValueError('seed must be an int in [0, 2147483647]')
            # Do not mutate caller-owned dataclass (e.g. shared experiment config).
            self.params = replace(self.params,seed=seed)
            self.network.seed = seed
            # V412 P2 D1-02: keep the checkpoint's V405 runtime seed
            # consistent with the actual reseeded world/PHY RNG state.
            contract = getattr(self, 'effective_contract_report_v405', None)
            if isinstance(contract, dict):
                overrides = contract.get('v405_executed_overrides')
                if isinstance(overrides, dict):
                    overrides['seed'] = seed
            self._clear_seeded_stream_lifetime_v398()
        from .host_masks import checked_reset_mask
        a = checked_reset_mask(done, self.envs)
        reset_mask = wp.array(a, dtype=wp.uint8, device=self.device)
        return self._reset_with_device_mask(reset_mask)

    def auto_reset_gpu(self):
        """Zero host-sync selective reset using the on-device `done` buffer."""
        return self._reset_with_device_mask(self.buffers["done"])

    def _update_blackout_aoi_v395(self, blocked):
        from zhang_xue.gpu.kernels.blackout_aoi_v395 import update_blackout_aoi_timed_v413
        w=self.buffers;p=self.params
        step_battery=(w['battery_pre_motion_v384'] if getattr(p,'zhang_reward_no_shield',False)
                      and 'battery_pre_motion_v384' in w else w['battery'])
        self._launch(update_blackout_aoi_timed_v413,(self.envs,6),[
            w['positions'],w['blackout_aoi_steps'],w['blackout_staleness_norm'],
            step_battery,self.blackout_wp,len(self.blackouts),int(self.blackout_r),
            int(self.bo_stride),int(p.blackout_shape_id),blocked,w['failed'],
            float(p.blackout_theta_f_s),float(getattr(p,'dt_s',1.0))])

    def _apply_blackout_penalty_v395(self, blocked):
        if self.params.w_blackout_aoi_v395<=0.0:return
        from zhang_xue.gpu.kernels.blackout_aoi_v395 import apply_blackout_penalty_v395
        w=self.buffers
        step_battery=(w['battery_pre_motion_v384'] if getattr(self.params,'zhang_reward_no_shield',False)
                      and 'battery_pre_motion_v384' in w else w['battery'])
        self._launch(apply_blackout_penalty_v395,self.envs,[
            w['blackout_staleness_norm'],step_battery,w['reward'],
            w['reward_components'],blocked,w['failed'],float(self.params.w_blackout_aoi_v395)])

    def _capture_hello_offers(self, failed=None):
        if not self.params.obs_schema_v2:
            return
        from zhang_xue.gpu.kernels.mission_v89_hello_peer import capture_hello_offer_v89, capture_hello_offer_v89_unfailed
        args = [self.network.state, self.buffers["positions"], self.buffers["velocities"]]
        if failed is None:
            self._launch(capture_hello_offer_v89, (self.envs, self.network.radio_n), args)
        else:
            self._launch(capture_hello_offer_v89_unfailed, (self.envs, self.network.radio_n), [*args, failed])

    def _update_phy(self, failed=None):
        from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67, compute_channel_gain_v67_unfailed
        n = self.network
        from zhang_xue.gpu.kernels.gcs_rf_v323 import build_rf_positions_v323, build_rf_positions_unfailed_v399
        # Ground-station logical/world coordinates remain (0,0,0).
        # Only the radio antenna position changes; UavNetSim A2A still handles
        # 3D distance+building LoS. GCS is not a flying drone.
        rf_args=[
            self.buffers["positions"],self.buffers["rf_positions"],float(self.params.gcs_rf_antenna_height_m),
        ]
        if failed is None:
            self._launch(build_rf_positions_v323, (self.envs, self.network.radio_n), rf_args)
        else:
            self._launch(build_rf_positions_unfailed_v399, (self.envs, self.network.radio_n), [*rf_args, failed])
        args = [
            self.buffers["rf_positions"], n.data["radio_alive"], self.build_wp, self.blackout_wp,
            n.data["gain"], 7, len(self.buildings), len(self.blackouts), self.blackout_r,
            20, 50.0, self.obstacle_model_id, float(self.params.per_building_loss_db), int(self.b_stride), int(self.bo_stride), int(self.params.blackout_shape_id),
        ]
        if failed is None:
            self._launch(compute_channel_gain_v67, (self.envs, 7), args)
        else:
            self._launch(compute_channel_gain_v67_unfailed, (self.envs, 7), [*args, failed])
        if getattr(self.params, 'neighbor82_v377', False):
            from zhang_xue.gpu.kernels.phy_v67 import update_radio_blackout_v396
            self._launch(update_radio_blackout_v396,(self.envs,n.radio_n),[
                self.buffers["rf_positions"],n.data["radio_alive"],self.blackout_wp,
                n.data["radio_in_blackout_v396"],n.radio_n,len(self.blackouts),
                int(self.blackout_r),20,50.0,int(self.bo_stride),int(self.params.blackout_shape_id),
                failed if failed is not None else self.buffers["failed"]])

    def _observe(self, failed=None):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67, compute_dirty_dest_v67_unfailed
        from zhang_xue.gpu.kernels.mission_v79_reset_obs import (_observe_core_v79, _observe_core_v79_unfailed, _observe_map_v79, _observe_map_v79_unfailed)
        n = self.network
        w = self.buffers
        p = self.params
        if failed is None:
            self._launch(compute_dirty_dest_v67, (self.envs, 6, 7), [n.state, n.dims])
        else:
            self._launch(compute_dirty_dest_v67_unfailed, (self.envs, 6, 7), [n.state, n.dims, failed])
        core=(_observe_core_v79 if failed is None else _observe_core_v79_unfailed)
        self._launch(core, (self.envs, 6), [
            n.state, n.dims, w["positions"], w["velocities"], w["battery"],
            self.blackout_wp, len(self.blackouts), self.blackout_r, int(self.bo_stride), int(self.params.blackout_shape_id),
            w["obs"], w["mask"], float(p.e_max_j), float(p.queue_capacity), float(p.v_max_mps),
            *([] if failed is None else [failed]),
        ])
        if p.emit_pooled_observation:
            use_fp32=bool(self.logmf==self.logme)
            if use_fp32:
                from zhang_xue.gpu.kernels.ds_fp32_obs_v404 import _observe_map_fp32_v404, _observe_map_fp32_v404_unfailed
            kernel=(_observe_map_fp32_v404 if use_fp32 else _observe_map_v79) if failed is None else (_observe_map_fp32_v404_unfailed if use_fp32 else _observe_map_v79_unfailed)
            self._launch(kernel, (self.envs, 6, 100), [
                n.state, w["positions"], w["episode_step"], w["obs"],
                *([float(self.logmf)] if use_fp32 else [self.logmf,self.logme]),
                float(p.ds_aoi_eta), float(p.t_ref_s),
                int(p.static_raw_count), int(p.zhang_max_fusion_v364),
                *([] if failed is None else [failed]),
            ])
        if p.obs_schema_v2 and not getattr(self,'_v409_skip_discarded_peer_obs',False):
            from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89, observe_hello_peers_v89_unfailed
            peer=observe_hello_peers_v89 if failed is None else observe_hello_peers_v89_unfailed
            self._launch(peer, (self.envs, self.network.dims.n_uav), [
                n.state, w["positions"], w["velocities"], w["obs"], float(p.v_max_mps),
                *([] if failed is None else [failed]),
            ])

    def step(self, continuous, discrete):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67_unfailed, resolve_compact3_v67_unfailed, inject_v67_unfailed
        from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248, finalize_rejected_v248
        from zhang_xue.gpu.kernels.mission_v79_kernels import _move_v79, _reward_v79, _sense_visible_v79, _sense_visible_v249
        from zhang_xue.gpu.kernels.mission_v79_motion_v414 import candidate_v79_v414, _move_active_v414
        w = self.buffers
        n = self.network
        p = self.params
        if tuple(continuous.shape) != (self.envs, 6, 2) or tuple(discrete.shape) != (self.envs, 6):
            raise ValueError("act shape should be (E,6,2) and (E,6)")
        from zhang_xue.gpu.kernels.blackout_aoi_v395 import snapshot_v79_step_blocked_v401
        # Snapshot pre-step done. Valid NEWLY done horizon ticks still get the
        # exact final-step blackout penalty (only prior-done ticks are blocked).
        self._launch(snapshot_v79_step_blocked_v401,self.envs,[
            w["done"],w["failed"],w["step_blocked"]])
        # D2-14: an invalid/incomplete MAC window must never reach motion or
        # debit. Reject existing overflows before injecting into the queue.
        self._launch(reject_mac_overflow_v248,self.envs,[n.data['overflow'],w['step_blocked'],w['failed'],w['safety_reason']])
        self._launch(compute_dirty_dest_v67_unfailed, (self.envs, 6, 7), [n.state, n.dims,w['step_blocked']])
        self._launch(resolve_compact3_v67_unfailed, (self.envs, 6), [n.state, n.dims, discrete, w["pos_xy"], n._dest_buf, w['step_blocked'],w['mask']])
        self._launch(inject_v67_unfailed, (self.envs, 6), [n.state, n.dims, n._dest_buf,w['step_blocked']])
        self._capture_hello_offers(w['step_blocked'])
        n.step(duration_us=1_000_000, max_events=p.max_events, tx_power_w=p.tx_power_w,
               cca_threshold_w=self.cca_w, noise_w=p.noise_power_w, snr_threshold=self.snr_lin,
               check_host_guards=False,failed=w['step_blocked'])
        self._launch(reject_mac_overflow_v248,self.envs,[n.data['overflow'],w['step_blocked'],w['failed'],w['safety_reason']])
        self._launch(candidate_v79_v414, (self.envs, 6), [continuous, w["velocities"], w["candidates"],w["step_blocked"],float(p.v_max_mps),float(p.a_max_mps2)])
        self._launch(_move_active_v414, self.envs, [
            w["positions"], w["velocities"], w["candidates"], w["v_safe"], w["pos_xy"],
            w["battery"], w["battery_comp"], self.build_wp, len(self.buildings), int(self.b_stride), n.state, w["failed"], w["safety_reason"],
            w["unsafe_mask"], w["intervention"], float(p.v_max_mps), float(p.a_max_mps2),
            float(p.uav_safe_distance_m), float(self.pa_dc_w),w['step_blocked'],
        ])
        self._launch(snapshot_v79_step_blocked_v401,self.envs,[w['done'],w['failed'],w['post_step_blocked']])
        self._update_phy(w['post_step_blocked'])
        self._update_blackout_aoi_v395(w['post_step_blocked'])
        sense_kernel = _sense_visible_v249 if p.scene_v240 else _sense_visible_v79
        if p.fov_radius_m != 50.0:
            from zhang_xue.gpu.kernels.sensing_v267 import _sense_visible_radius_v267
            sense_kernel = _sense_visible_radius_v267
        sense_args = [
            n.state, w["positions"], w["truth"], w["episode_step"], w["episode_id"],
            w["battery"], w["unsafe_mask"], w["post_step_blocked"], self.build_wp, len(self.buildings), int(self.b_stride),
            int(p.seed), float(p.pd), float(p.pf), float(p.ds_aoi_eta),
            int(p.static_raw_count), int(p.sensor_revisit_cooldown_steps),
        ]
        if p.fov_radius_m != 50.0:
            sense_args.extend([float(p.fov_radius_m),int(p.scene_v240)])
        self._launch(sense_kernel, (self.envs, 6), sense_args)
        from zhang_xue.gpu.mission_v79_reward_dispatch_v405 import launch_reward_v405
        launch_reward_v405(self)
        self._apply_blackout_penalty_v395(w['post_step_blocked'])
        self._observe(w["post_step_blocked"])
        return w["obs"], w["mask"], w["reward"], w["terminated"], w["truncated"], w["done"]

    def guard(self):
        errors = self.network.data["overflow"].numpy()
        failed = self.buffers["failed"].numpy()
        if np.any(errors):
            raise RuntimeError(f"Warp packet event/gen overflow in {int(np.count_nonzero(errors))} worlds")
        if np.any(failed):
            raise RuntimeError(f"unsafe flight or sampling error in {int(np.count_nonzero(failed))} worlds")
        if not np.isfinite(self.buffers["obs"].numpy()).all():
            raise FloatingPointError("nonfinite observations")
        truth = self.buffers["truth"].numpy()
        sums = truth.sum(axis=1)
        return {
            "environments": self.envs,
            "episode_steps": int(self.buffers["episode_step"].numpy().max()),
            "active_truth_per_world_min": int(sums.min()),
            "active_truth_per_world_max": int(sums.max()),
            "distinct_target_layouts": int(np.unique(truth, axis=0).shape[0]),
        }
