"""V79 GPU-vectorized Warp UAV Mission Runtime (YAML-synchronized, masked selective reset).

Resolves V78 P0/P1 defects while keeping `mission_v78.py` untouched for V78 test compatibility:
- `GPUWorldV79Params.from_yaml()` eliminates YAML <-> runtime mismatch (`12.0 dB` vs `20.0 dB`).
- Selective `reset(done)` / `auto_reset_gpu()` uses `step_v67_masked` so non-reset worlds never
  experience +0.6s radio clock drift.
- Separates `terminated` and `truncated` so learners never zero Bellman bootstrap at horizon.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    v_max_mps: float = 15.0
    a_max_mps2: float = 5.0
    uav_safe_distance_m: float = 50.0
    e_max_j: float = 180000.0
    pd: float = 0.85
    pf: float = 0.03
    ds_mf: float = 0.80
    ds_me: float = 0.80
    ds_aoi_eta: float = 0.02
    static_raw_count: bool = False
    sensor_revisit_cooldown_steps: int = 0  # optional DS sensitivity, 0 preserves canonical
    obs_schema_v2: bool = False
    # V103 DS-only: Bayesian log-odds backend removed from active Warp runtime.
    shared_coverage_reward: bool = False
    exploration_reward_mode: str = "ds_ignorance"
    confirm_th: float = 0.90
    ds_uncertainty_ceiling: float = 0.20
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

    def validate(self) -> None:
        if type(self.enable_strongest_capture) is not bool:
            raise ValueError("enable_strongest_capture must be boolean (opt-in experimental mode)")
        # V167 N001: strict type & finiteness checks (reject bool-as-int, float-as-int, NaN, invalid str)
        if type(self.envs) is not int or type(self.horizon) is not int or not (1 <= self.envs <= 8192 and 1 <= self.horizon <= 1999):
            raise ValueError("envs must be int in [1, 8192] and horizon must be int in [1, 1999] (int32 NEVER_US=2e9 us ceiling)")
        # V168 N007: Warp int32 seed wraps modulo 2**32; reject colliding seeds.
        if type(self.seed) is not int or not 0 <= self.seed <= 2**31-1:
            raise ValueError("seed must be an int in [0, 2147483647]")
        if type(self.device) is not str or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        for bname in ("enable_fp_unlatch", "enable_tp_unlatch", "enable_peer", "enable_data_mule", "decentralized_peer_select"):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be boolean")
        if type(self.random_geometry) is not bool or type(self.randomize_sizes) is not bool or type(self.num_targets) is not int:
            raise ValueError("V230/V231 scenario flags/num_targets must be strongly typed")
        if self.randomize_sizes and not self.random_geometry:
            raise ValueError("randomize_sizes requires random_geometry")
        if type(self.rectangular_buildings) is not bool or (self.rectangular_buildings and not (self.random_geometry and self.randomize_sizes)):
            raise ValueError("V234 rectangular_buildings requires randomized geometry/sizes")
        if type(self.blackout_shape_id) is not int or self.blackout_shape_id not in (0,1,2):
            raise ValueError("blackout_shape_id must be 0, 1, or 2")
        if (type(self.blackout_radius_min_m) is not int or type(self.blackout_radius_max_m) is not int
                or not 1 <= self.blackout_radius_min_m <= self.blackout_radius_max_m <= 500):
            raise ValueError("blackout_radius_min_m/max_m must be valid integer bounds")
        if self.blackout_shape_id == 2 and not self.random_geometry:
            raise ValueError("metric circle blackout requires random geometry")
        if self.blackout_shape_id and not self.randomize_sizes:
            raise ValueError("circular blackout requires randomize_sizes")
        if type(self.uav_initialization_id) is not int or self.uav_initialization_id not in (0,1):
            raise ValueError("uav_initialization_id must be 0 or 1")
        if type(self.launch_radius_m) not in (int,float) or not math.isfinite(self.launch_radius_m):
            raise ValueError("launch_radius_m must be finite")
        if self.uav_initialization_id and not (
            self.random_geometry and self.envs>=1 and self.launch_radius_m==(150.0 if self.scene_v240 else 200.0)
            and self.uav_safe_distance_m==50.0
            and (self.gcs_x_m,self.gcs_y_m,self.gcs_z_m)==(0.0,0.0,0.0)
        ):
            raise ValueError("V232 GCS quarter-disk requires random geometry, 200m radius, 50m spacing, origin GCS")
        if not (1 <= self.num_targets <= 400):
            raise ValueError("V230 num_targets outside 1..400")
        if type(self.scene_v240) is not bool:
            raise ValueError("scene_v240 must be bool")
        if self.scene_v240:
            if not (self.random_geometry and self.randomize_sizes and self.rectangular_buildings
                    and self.blackout_shape_id == 2 and self.num_buildings == 15
                    and self.num_blackouts == 7 and self.num_targets == 30
                    and self.launch_radius_m == 150.0 and self.gcs_target_exclusion_m == 201.0
                    and self.blackout_radius_min_m == 100 and self.blackout_radius_max_m == 140
                    and (self.gcs_x_m,self.gcs_y_m,self.gcs_z_m)==(0.0,0.0,0.0)):
                raise ValueError("V240 invalid geometry: require U6 R150, 15 buildings, 7 blackouts, 30 targets GCS exclusion 201m")
        else:
            if self.gcs_target_exclusion_m != 0.0:
                raise ValueError("gcs_target_exclusion_m unsupported without scene_v240")
            if self.random_geometry and (self.num_buildings != 10 or self.num_blackouts != 5 or self.num_targets != 25):
                raise ValueError("V230 currently requires 10 random buildings, 5 blackouts, 25 targets")
        if any(not math.isfinite(v) for v in (self.gcs_x_m,self.gcs_y_m,self.gcs_z_m)):
            raise ValueError("Invalid GCS position")
        # V161: direct Params construction must obey the same unsupported-feature
        # contract as from_scenario(). TP unlatch is not implemented by GPU kernels.
        if self.enable_tp_unlatch:
            raise ValueError("enable_tp_unlatch=True unsupported by Warp GPU runtime")
        if not self.enable_peer and self.enable_data_mule:
            raise ValueError("enable_data_mule=True requires enable_peer=True")
        if self.obstacle_model not in ("binary_nlos", "multi_obstacle", "rf_opaque"):
            raise ValueError(f"Unsupported obstacle_model: {self.obstacle_model!r}")
        if type(self.queue_capacity) is not int or not (1 <= self.queue_capacity <= 127):
            raise ValueError("queue_capacity must be int in [1, 127]")
        if type(self.per_building_loss_db) not in (int, float) or not math.isfinite(self.per_building_loss_db) or self.per_building_loss_db < 0.0:
            raise ValueError("per_building_loss_db must be finite non-negative")
        # V166 RF parameter fail-closed: NaN in CCA/SINR silently disables
        # threshold comparisons in CUDA MAC kernels and poisons the experiment.
        # These are logarithmic dB values, so finite negative values are valid.
        for name in ("cca_threshold_dbm", "snr_threshold_db"):
            v = getattr(self, name)
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"{name} must be finite")
            # Finite dB extremes can still overflow math.pow or underflow
            # when converted to float32 linear PHY thresholds.
            exponent10 = v / 10.0 - (3.0 if name == "cca_threshold_dbm" else 0.0)
            f32 = np.finfo(np.float32)
            if not math.log10(f32.tiny) <= exponent10 <= math.log10(f32.max):
                raise ValueError(f"{name} must map to a finite normal float32 threshold")
        for name in ("noise_power_w", "tx_power_w", "uav_alt_m", "v_max_mps",
                     "a_max_mps2", "uav_safe_distance_m", "e_max_j", "t_ref_s"):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive")
        for name in ("pd", "pf", "ds_mf", "ds_me", "confirm_th", "ds_uncertainty_ceiling"):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or not 0.0 < x < 1.0:
                raise ValueError(f"{name} must be strictly in (0, 1)")
        if self.pf >= self.pd:
            raise ValueError("pf must be smaller than pd")
        if type(self.max_events) is not int or self.max_events < 1 or self.max_events > 1_000_000:
            raise ValueError("max_events must be int within [1, 1000000]")
        if type(self.ds_aoi_eta) not in (int, float) or not math.isfinite(self.ds_aoi_eta) or self.ds_aoi_eta < 0.0:
            raise ValueError("ds_aoi_eta must be finite and nonnegative")
        # V127 C101: fail-closed non-negative finite check on all reward weights
        for name in (
            "r_tp", "r_fp", "fp_hold", "safety_failure_penalty", "w_aoi",
            "w_loc_team", "w_blocked_motion", "lambda_b", "continuous_aoi_penalty_w",
        ):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        # V103 DS-only validation enforced via from_scenario()
        if type(self.shared_coverage_reward) is not bool:
            raise ValueError("shared_coverage_reward must be boolean")
        if self.exploration_reward_mode not in ("ds_ignorance", "deng_entropy", "first_visit"):
            raise ValueError("exploration_reward_mode must be ds_ignorance, deng_entropy or first_visit")
        if self.shared_coverage_reward and self.exploration_reward_mode != "ds_ignorance":
            raise ValueError("Cannot combine shared_coverage_reward with non-default exploration_reward_mode")
        if type(self.obs_schema_v2) is not bool:
            raise ValueError("obs_schema_v2 must be boolean")
        if type(self.static_raw_count) is not bool:
            raise ValueError("static_raw_count must be boolean")
        if (type(self.sensor_revisit_cooldown_steps) is not int or
                not 0 <= self.sensor_revisit_cooldown_steps <= self.horizon):
            raise ValueError('GPU sensor cooldown must lie in [0, horizon]')
        if self.static_raw_count and self.ds_aoi_eta != 0.0:
            raise ValueError("raw uint16 counts cannot be decayed; AoI uses timestamps")

    @classmethod
    def from_scenario(cls, scenario, *, envs: int = 4, device: str = "cpu", seed: int = 44, **overrides) -> "GPUWorldV79Params":
        if getattr(scenario, 'sensor_rng_mode', 'sequential') != 'sequential':
            raise ValueError('V124 CPU-only keyed RNG has no Warp common-random-number parity')
        if getattr(scenario, "enable_gimbal_azimuth_action", False):
            raise ValueError(
                "V123 fail closed: gimbal azimuth has CPU-only physics; Warp 3-action "
                "kernel/observation parity and calibrated angle-dependent Pd/Pf are absent"
            )
        if scenario.num_uavs != 6 or scenario.grid_w != 20 or abs(scenario.map_size_m - 1000.0) > 1e-6:
            raise ValueError("WarpParallelMissionV79 currently supports 6 UAVs on 20x20 (1000m) map")
        if scenario.comm_action_mode != "compact_3":
            raise ValueError("WarpParallelMissionV79 requires comm_action_mode='compact_3'")
        if scenario.enable_tx_power_control:
            raise ValueError("WarpParallelMissionV79 does not support per-UAV learned TX power")
        if not scenario.aoi_ewma_end_to_end:
            raise ValueError("WarpParallelMissionV79 requires aoi_ewma_end_to_end=True")
        if scenario.belief_inference_mode != "dempster_shafer":
            raise ValueError(
                f"V103 Warp runtime is DS-only; got belief_inference_mode={scenario.belief_inference_mode!r}"
            )
        if scenario.randomize_geometry:
            required=(30,15,7) if scenario.scene_v240 else (25,10,5)
            if (scenario.num_targets,scenario.num_buildings,scenario.num_blackouts)!=required or (scenario.gcs_x_m, scenario.gcs_y_m, scenario.gcs_z_m)!=(0.,0.,0.):
                raise ValueError(f"V240/V230 geometry requires counts {required} and GCS=(0,0,0)")
        elif (scenario.num_targets != 15 or scenario.num_buildings != 5 or scenario.num_blackouts != 2
              or (scenario.gcs_x_m, scenario.gcs_y_m, scenario.gcs_z_m) != (50.0, 50.0, 15.0)):
            raise ValueError("Non-V230 V157 num_targets/geometry/GCS must remain frozen")
        # Fail closed: the GPU kernels are not general-purpose interpreters of EnvConfigV54.
        # Quietly accepting an unsupported YAML knob silently changes the scientific experiment.
        required_exact = {
            "dt_s": 1.0, "fov_radius_m": 50.0,
            "obs_map_side": 10, "obs_pool_mode": "semantic",
            "ds_fusion_mode": "sum", "evidence_calibration": "paper_fixed",
            "safety_mode": "kinematic_shield", "enable_3d_sensing_occlusion": True,
            "enable_accel_energy": False, "network_substeps": 1,
            "coalesce_duplicate_queue": False, "reward_scale_mode": "raw",
            "aoi_reward_mode": "exponential", "battery_termination_mode": "all_depleted",
            "safety_failure_terminate": True, "w_p2p": 0.0,
            "enable_tp_unlatch": False, "scale_obstacles_with_map": True,
            "peer_reward_mode": "info_gain",
            "target_min_separation_m": 0.0,
            "mac_difs_us": 50, "mac_sifs_us": 10, "mac_slot_us": 20,
            "mac_cw_min": 31, "mac_max_retries": 5, "mac_ack_timeout_us": 180,
        }
        for field, expected in required_exact.items():
            actual = getattr(scenario, field)
            if actual != expected:
                raise ValueError(
                    f"Unsupported GPU YAML {field}={actual!r}; this Warp build only models "
                    f"{field}={expected!r}. Do not label a non-parity run as supported."
                )
        eta = float(scenario.ds_aoi_eta)
        if scenario.gcs_target_exclusion_m != (201.0 if scenario.scene_v240 else 0.0):
            raise ValueError("Unsupported gcs_target_exclusion_m for this Warp build")
        kwargs = dict(
            envs=envs, device=device, seed=seed,
            scene_v240=bool(scenario.scene_v240),
            gcs_target_exclusion_m=float(scenario.gcs_target_exclusion_m),
            queue_capacity=int(scenario.mac_queue_capacity),
            num_targets=int(scenario.num_targets),
            random_geometry=bool(scenario.randomize_geometry),
            randomize_sizes=bool(scenario.randomize_sizes),
            rectangular_buildings=(scenario.obstacle_shape=="rectangle"),
            blackout_shape_id={"manhattan":0,"circle":1,"circle_m":2}[scenario.blackout_shape],
            blackout_radius_min_m=int(scenario.blackout_radius_min_m),
            blackout_radius_max_m=int(scenario.blackout_radius_max_m),
            uav_initialization_id=(0 if scenario.uav_initialization == "legacy_fixed" else 1),
            launch_radius_m=float(scenario.launch_radius_m),
            num_buildings=int(scenario.num_buildings),
            num_blackouts=int(scenario.num_blackouts),
            gcs_x_m=float(scenario.gcs_x_m),
            gcs_y_m=float(scenario.gcs_y_m),
            gcs_z_m=float(scenario.gcs_z_m),
            obstacle_model=str(scenario.rf_obstacle_model),
            per_building_loss_db=float(scenario.rf_per_building_loss_db),
            noise_power_w=float(scenario.mac_noise_power_w),
            tx_power_w=float(scenario.tx_power_w),
            cca_threshold_dbm=float(scenario.mac_cca_threshold_dbm),
            snr_threshold_db=float(scenario.mac_snr_threshold_db),
            horizon=int(scenario.safety_horizon_s),
            uav_alt_m=float(scenario.uav_alt_m),
            v_max_mps=float(scenario.v_max_mps),
            a_max_mps2=float(scenario.a_max_mps2),
            uav_safe_distance_m=float(scenario.uav_safe_distance_m),
            e_max_j=float(scenario.e_max_j),
            pd=float(scenario.pd), pf=float(scenario.pf),
            ds_mf=float(scenario.ds_mf), ds_me=float(scenario.ds_me),
            ds_aoi_eta=eta,
            static_raw_count=(scenario.static_evidence_mode == "raw_u16_count"),
            sensor_revisit_cooldown_steps=int(scenario.sensor_revisit_cooldown_steps),
            obs_schema_v2=bool(scenario.obs_schema_v2),
            shared_coverage_reward=bool(getattr(scenario, 'shared_coverage_reward', False)),
            exploration_reward_mode=str(getattr(scenario, 'exploration_reward_mode', 'ds_ignorance')),
            enable_tp_unlatch=bool(getattr(scenario, 'enable_tp_unlatch', False)),
            confirm_th=float(scenario.confirm_th),
            ds_uncertainty_ceiling=float(scenario.ds_uncertainty_ceiling),
            r_tp=float(scenario.r_tp), r_fp=float(scenario.r_fp),
            fp_hold=float(scenario.fp_hold),
            enable_fp_unlatch=bool(scenario.enable_fp_unlatch),
            safety_failure_penalty=float(scenario.safety_failure_penalty),
            w_aoi=float(scenario.w_aoi), w_loc_team=float(scenario.w_loc_team),
            w_blocked_motion=float(scenario.w_blocked_motion),
            lambda_b=float(scenario.lambda_b),
            continuous_aoi_penalty_w=float(scenario.continuous_aoi_penalty_w),
            t_ref_s=float(scenario.t_ref_s),
            enable_peer=bool(scenario.enable_peer_dissemination),
            # PEER=OFF cannot forward custody; inactive mule must also be a
            # no-op for actor ACK telemetry (paired 2x2 PEER x mule ablation).
            enable_data_mule=bool(scenario.enable_peer_dissemination and scenario.enable_data_mule_forwarding),
            decentralized_peer_select=bool(scenario.compact3_decentralized_peer_select),
        )
        kwargs.update(overrides)
        params = cls(**kwargs)
        params.validate()
        return params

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
        self.pa_dc_w = 0.5 + params.tx_power_w / 0.20
        self.network = WarpCompressedRadioNetworkV67(
            params.envs, num_uavs=6, grid_w=20, device=params.device, seed=params.seed,
            q_cap=params.queue_capacity, enable_peer=params.enable_peer,
            enable_data_mule=params.enable_data_mule,
            decentralized_peer_select=params.decentralized_peer_select,
            aoi_ewma=True, aoi_eta=params.ds_aoi_eta,
            enable_peer_telemetry=params.obs_schema_v2,
            enable_strongest_capture=params.enable_strongest_capture,
        )
        specs = {
            "positions": ((params.envs, 7, 3), wp.float32),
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
            self.build_wp = wp.zeros((self.envs * params.num_buildings, 4), dtype=wp.float32, device=params.device)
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
        self.obstacle_model_id = ("binary_nlos", "multi_obstacle", "rf_opaque").index(params.obstacle_model)
        self.logmf = math.log1p(-params.ds_mf)
        self.logme = math.log1p(-params.ds_me)
        self.reset()

    def _launch(self, kernel, dim, inputs):
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def _reset_with_device_mask(self, done_wp):
        from zhang_xue.gpu.kernels.mission_v79_reset_obs import (
            _finalize_reset_v79, _reset_world_v79, _clear_masked_diagnostics_v79, step_v67_masked,
        )
        from zhang_xue.gpu.kernels.reset_v67 import reset_cells_v67, reset_world_v67
        w = self.buffers
        n = self.network
        self._launch(reset_world_v67, self.envs, [n.state, n.dims, done_wp, int(self.params.seed)])
        self._launch(reset_cells_v67, (self.envs, 400), [n.state, n.dims, done_wp])
        if self.params.random_geometry:
            from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
            self._launch(reset_random_scene_v230, self.envs, [
                done_wp, w["episode_id"], self.build_wp, self.blackout_wp,
                w["launch_xy"], w["geometry_error"], len(self.buildings), len(self.blackouts), int(self.params.seed),
                int(self.params.randomize_sizes), int(self.params.blackout_shape_id),
                int(self.params.uav_initialization_id), float(self.params.launch_radius_m),
                int(self.params.rectangular_buildings),
                int(self.params.blackout_radius_min_m), int(self.params.blackout_radius_max_m),
                int(self.params.scene_v240),
            ])
        u_prev_init = (math.log(3.0) / math.log(5.0)) if self.params.exploration_reward_mode == "deng_entropy" else 1.0
        self._launch(_reset_world_v79, self.envs, [
            w["positions"], w["velocities"], w["battery"], w["battery_comp"], w["truth"], w["team_u_prev"],
            w["gcs_tp"], w["gcs_tp_active"], w["gcs_tp_drops"], w["gcs_fp"], w["gcs_fp_ever"],
            w["episode_step"], w["episode_id"],
            done_wp, w["terminated"], w["truncated"], w["failed"], w["unsafe_mask"],
            w["reward"], w["intervention"], w["pos_xy"], self.legal, int(len(self.legal)),
            int(self.params.num_targets), self.build_wp, len(self.buildings), int(self.b_stride),
            int(self.params.random_geometry), w["target_legal_mask"], w["target_reservoir"],
            float(self.params.gcs_target_exclusion_m), int(self.params.scene_v240),
            float(self.params.gcs_x_m), float(self.params.gcs_y_m), float(self.params.gcs_z_m),
            w["geometry_error"], w["launch_xy"], int(self.params.uav_initialization_id),
            float(self.params.e_max_j), float(self.params.uav_alt_m), int(self.params.seed),
            float(u_prev_init),
        ])
        self._launch(_clear_masked_diagnostics_v79, self.envs, [
            done_wp, w["termination_reason"], w["safety_reason"], w["reward_components"],
        ])
        self._update_phy()
        self._capture_hello_offers()
        # Masked HELLO warmup: ONLY reset worlds advance 600ms; running worlds stay frozen!
        self._launch(step_v67_masked, self.envs, [
            n.state, n.dims, done_wp, 600_000, int(self.params.max_events),
            float(self.params.tx_power_w), float(self.cca_w),
            float(self.params.noise_power_w), float(self.snr_lin),
        ])
        self._launch(_finalize_reset_v79, self.envs, [n.state, done_wp])
        self._observe()
        return w["obs"], w["mask"]

    def reset(self, done: Optional[np.ndarray] = None):
        a = np.ones(self.envs, dtype=np.uint8) if done is None else np.asarray(done, dtype=np.uint8)
        if a.shape != (self.envs,):
            raise ValueError("done mask shape mismatch")
        wp.copy(self.buffers["done"], wp.array(a, dtype=wp.uint8, device=self.device))
        return self._reset_with_device_mask(self.buffers["done"])

    def auto_reset_gpu(self):
        """Zero host-sync selective reset using the on-device `done` buffer."""
        return self._reset_with_device_mask(self.buffers["done"])

    def _capture_hello_offers(self):
        if not self.params.obs_schema_v2:
            return
        from zhang_xue.gpu.kernels.mission_v89_hello_peer import capture_hello_offer_v89
        self._launch(capture_hello_offer_v89, (self.envs, 7), [
            self.network.state, self.buffers["positions"], self.buffers["velocities"],
        ])

    def _update_phy(self):
        from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
        n = self.network
        self._launch(compute_channel_gain_v67, (self.envs, 7), [
            self.buffers["positions"], n.data["radio_alive"], self.build_wp, self.blackout_wp,
            n.data["gain"], 7, len(self.buildings), len(self.blackouts), self.blackout_r,
            20, 50.0, self.obstacle_model_id, float(self.params.per_building_loss_db), int(self.b_stride), int(self.bo_stride), int(self.params.blackout_shape_id),
        ])

    def _observe(self):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67
        from zhang_xue.gpu.kernels.mission_v79_reset_obs import _observe_core_v79, _observe_map_v79
        n = self.network
        w = self.buffers
        p = self.params
        self._launch(compute_dirty_dest_v67, (self.envs, 6, 7), [n.state, n.dims])
        self._launch(_observe_core_v79, (self.envs, 6), [
            n.state, n.dims, w["positions"], w["velocities"], w["battery"],
            self.blackout_wp, len(self.blackouts), self.blackout_r, int(self.bo_stride), int(self.params.blackout_shape_id),
            w["obs"], w["mask"], float(p.e_max_j), float(p.queue_capacity), float(p.v_max_mps),
        ])
        self._launch(_observe_map_v79, (self.envs, 6, 100), [
            n.state, w["positions"], w["episode_step"], w["obs"],
            self.logmf, self.logme, float(p.ds_aoi_eta), float(p.t_ref_s),
            int(p.static_raw_count),
        ])
        if p.obs_schema_v2:
            from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89
            self._launch(observe_hello_peers_v89, (self.envs, 6), [
                n.state, w["positions"], w["velocities"], w["obs"], float(p.v_max_mps),
            ])

    def step(self, continuous, discrete):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67, resolve_compact3_v67, inject_v67
        from zhang_xue.gpu.kernels.mission_v79_kernels import _move_v79, _reward_v79, _sense_visible_v79
        from zhang_xue.gpu.mission_v78 import _candidate_v78
        w = self.buffers
        n = self.network
        p = self.params
        if tuple(continuous.shape) != (self.envs, 6, 2) or tuple(discrete.shape) != (self.envs, 6):
            raise ValueError("act shape should be (E,6,2) and (E,6)")
        self._launch(compute_dirty_dest_v67, (self.envs, 6, 7), [n.state, n.dims])
        self._launch(resolve_compact3_v67, (self.envs, 6), [n.state, n.dims, discrete, w["pos_xy"], n._dest_buf])
        self._launch(inject_v67, (self.envs, 6), [n.state, n.dims, n._dest_buf])
        self._capture_hello_offers()
        n.step(duration_us=1_000_000, max_events=p.max_events, tx_power_w=p.tx_power_w,
               cca_threshold_w=self.cca_w, noise_w=p.noise_power_w, snr_threshold=self.snr_lin,
               check_host_guards=False)
        self._launch(_candidate_v78, (self.envs, 6), [continuous, w["velocities"], w["candidates"]])
        self._launch(_move_v79, self.envs, [
            w["positions"], w["velocities"], w["candidates"], w["v_safe"], w["pos_xy"],
            w["battery"], w["battery_comp"], self.build_wp, len(self.buildings), int(self.b_stride), n.state, w["failed"], w["safety_reason"],
            w["unsafe_mask"], w["intervention"], float(p.v_max_mps), float(p.a_max_mps2),
            float(p.uav_safe_distance_m), float(self.pa_dc_w),
        ])
        self._update_phy()
        self._launch(_sense_visible_v79, (self.envs, 6), [
            n.state, w["positions"], w["truth"], w["episode_step"], w["episode_id"],
            w["battery"], w["unsafe_mask"], w["failed"], self.build_wp, len(self.buildings), int(self.b_stride),
            int(p.seed), float(p.pd), float(p.pf), float(p.ds_aoi_eta),
            int(p.static_raw_count), int(p.sensor_revisit_cooldown_steps),
        ])
        self._launch(_reward_v79, self.envs, [
            n.state, w["truth"], w["team_u_prev"], w["gcs_tp"], w["gcs_tp_active"], w["gcs_tp_drops"],
            w["gcs_fp"], w["gcs_fp_ever"],
            w["battery"], w["episode_step"], w["failed"], w["intervention"], w["reward"],
            w["reward_components"], w["terminated"], w["truncated"], w["done"], w["termination_reason"], self.logmf, self.logme,
            float(p.ds_aoi_eta), int(p.static_raw_count),
            float(p.confirm_th), float(p.ds_uncertainty_ceiling),
            float(p.r_tp), float(p.r_fp), float(p.fp_hold), int(p.enable_fp_unlatch),
            float(p.safety_failure_penalty), float(p.w_aoi), float(p.w_loc_team),
            float(p.w_blocked_motion), float(p.lambda_b), float(p.continuous_aoi_penalty_w),
            float(p.t_ref_s), int(p.horizon), int(p.shared_coverage_reward),
            {"ds_ignorance": 0, "deng_entropy": 1, "first_visit": 2}[p.exploration_reward_mode], int(p.num_targets),
        ])
        self._observe()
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
