"""Validation and YAML projection for the Warp V79 mission parameters."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .mission_v79 import GPUWorldV79Params

def validate_v79_params(self) -> None:
    for name in ("overlap_weighted_sinr_optin", "decouple_wait_ack", "pdr_cohort_v308_optin", "upstream_hello_jitter"):
        if type(getattr(self, name)) is not bool:
            raise ValueError(f"{name} must be bool")
    if type(self.source_multichannel) is not bool:
        raise ValueError("source_multichannel must be boolean")
    if type(self.zhang_max_fusion_v364) is not bool:
        raise ValueError("zhang_max_fusion_v364 must be boolean")
    if self.zhang_max_fusion_v364 and not self.static_raw_count:
        raise ValueError("Zhang MAX requires static_raw_count=True; AoI is upload-delay mass discount")
    if self.source_multichannel and self.routing_profile not in ("dsdv", "neighbor82"):
        raise ValueError("V403 UavNetSim 1/6/11 channel port requires DSDV or opt-in Neighbor82")
    if type(self.gcs_rf_antenna_height_m) not in (float,int) or (
        not math.isfinite(self.gcs_rf_antenna_height_m) or not 0.0 <= self.gcs_rf_antenna_height_m <= 30.0
    ):
        raise ValueError("gcs_rf_antenna_height_m must be finite height above logical GCS in [0,30]")
    if type(self.enable_strongest_capture) is not bool:
        raise ValueError("enable_strongest_capture must be boolean (opt-in experimental mode)")
    # V167 N001: strict type & finiteness checks (reject bool-as-int, float-as-int, NaN, invalid str)
    if type(self.envs) is not int or type(self.horizon) is not int or not (1 <= self.envs <= 8192 and 1 <= self.horizon <= 1980):
        raise ValueError("envs must be int in [1, 8192] and horizon must be int in [1, 1980] (20s deadline headroom before int32 NEVER_US=2e9)")
    if type(self.fov_radius_m) not in (float, int) or not math.isfinite(self.fov_radius_m) or not 0 < self.fov_radius_m <= 250.0:
        raise ValueError("fov_radius_m must be finite in (0,250] for bounded Warp sensing")
    # V168 N007: Warp int32 seed wraps modulo 2**32; reject colliding seeds.
    if type(self.seed) is not int or not 0 <= self.seed <= 2**31-1:
        raise ValueError("seed must be an int in [0, 2147483647]")
    if type(self.device) is not str or not self.device.strip():
        raise ValueError("device must be a non-empty string")
    for bname in ("dsdv_app_ack_priority_v388", "coalesce_queued_app_ack_v388", "enable_fp_unlatch", "enable_tp_unlatch", "enable_peer", "enable_data_mule", "decentralized_peer_select"):
        if type(getattr(self, bname)) is not bool:
            raise ValueError(f"{bname} must be boolean")
    if type(self.random_geometry) is not bool or type(self.randomize_sizes) is not bool or type(self.num_targets) is not int:
        raise ValueError("V230/V231 scenario flags/num_targets must be strongly typed")
    if self.randomize_sizes and not self.random_geometry:
        raise ValueError("randomize_sizes requires random_geometry")
    if type(self.rectangular_buildings) is not bool or (self.rectangular_buildings and not (self.random_geometry and self.randomize_sizes)):
        raise ValueError("V234 rectangular_buildings requires randomized geometry/sizes")
    roof = self.rect_building_height_m
    if type(roof) not in (int, float) or not math.isfinite(roof) or not 0.0 < roof <= 1000.0:
        raise ValueError("rect_building_height_m must be finite in (0, 1000]")
    if roof != 75.0 and not (self.scene_v240 and self.rectangular_buildings and self.uav_alt_m < roof):
        raise ValueError("custom rectangle roofs require a V240 scene and flight altitude below the roof")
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
                and self.uav_initialization_id == 1
                and self.blackout_shape_id == 2
                and (self.num_buildings, self.num_targets, self.num_blackouts) in ((15, 30, 7), (20, 30, 7), (20, 40, 7), (10, 15, 3), (15, 25, 5))
                and self.launch_radius_m == 150.0 and self.gcs_target_exclusion_m == 201.0
                and self.blackout_radius_min_m == 100 and self.blackout_radius_max_m == 140
                and (self.gcs_x_m,self.gcs_y_m,self.gcs_z_m)==(0.0,0.0,0.0)):
            raise ValueError("V240/V293 invalid geometry: allowed (buildings,targets,blackouts) tuples (15,30,7), (20,30,7), (20,40,7), (10,15,3); GCS exclusion 201m and spawn R150m")
    else:
        if self.gcs_target_exclusion_m != 0.0:
            raise ValueError("gcs_target_exclusion_m unsupported without scene_v240")
        if self.random_geometry and (self.num_buildings != 10 or self.num_blackouts != 5 or self.num_targets != 25):
            raise ValueError("V230 currently requires 10 random buildings, 5 blackouts, 25 targets")
    if any(not math.isfinite(v) for v in (self.gcs_x_m,self.gcs_y_m,self.gcs_z_m)):
        raise ValueError("Invalid GCS position")
    # V161: direct Params construction must obey the same unsupported-feature
    # contract as from_scenario(). TP unlatch is not implemented by GPU kernels.
    if not self.enable_peer and self.enable_data_mule:
        raise ValueError("enable_data_mule=True requires enable_peer=True")
    if self.obstacle_model == "rooftop_knife_edge" and not (self.scene_v240 and self.rectangular_buildings):
        raise ValueError("rooftop_knife_edge requires the V240-family rectangular scene")
    if self.obstacle_model not in ("binary_nlos", "multi_obstacle", "rf_opaque", "rooftop_knife_edge", "uavnetsim_a2a"):
        raise ValueError(f"Unsupported obstacle_model: {self.obstacle_model!r}")
    if type(self.cw_inclusive_upper) is not int or self.cw_inclusive_upper not in (0, 1):
        raise ValueError("cw_inclusive_upper must be exactly int 0 or 1")
    if self.obstacle_model == "uavnetsim_a2a" and (
        self.cw_inclusive_upper != 0 or not self.enable_strongest_capture
    ):
        raise ValueError("uavnetsim_a2a requires upstream CW endpoint and opt-in strongest capture")
    if type(self.e2e_window_per_destination) is not int or self.e2e_window_per_destination not in (1, 2, 4):
        raise ValueError("e2e_window_per_destination must be one of 1, 2, 4")
    if type(self.packet_entries_per_frame) is not int or not (1 <= self.packet_entries_per_frame <= 62):
        raise ValueError("packet_entries_per_frame must be int in [1, 62]")
    if type(self.data_frame_profile) is not str or self.data_frame_profile not in (
        "v300_legacy", "uavnetsim_header", "uavnetsim_plus_ds_app"
    ):
        raise ValueError("data_frame_profile must be v300_legacy, uavnetsim_header or uavnetsim_plus_ds_app")
    if self.routing_profile not in ("legacy", "greedy", "dsdv", "neighbor82"):
        raise ValueError("routing_profile must be legacy, greedy, dsdv or neighbor82")
    if self.routing_profile == "neighbor82" and not getattr(self, "neighbor82_v377", False):
        raise ValueError("neighbor82 routing_profile requires neighbor82_v377 packet mode")
    if self.routing_profile != "legacy" and self.obstacle_model != "uavnetsim_a2a":
        raise ValueError("V312 upstream routing requires UavNetSim A2A PHY")
    if type(self.queue_capacity) is not int or not (1 <= self.queue_capacity <= 200):
        raise ValueError("queue_capacity must be int in [1, 200]")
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
    for name in ("pd", "pf", "ds_mf", "ds_me", "confirm_th"):
        x = getattr(self, name)
        if type(x) not in (int, float) or not math.isfinite(x) or not 0.0 < x < 1.0:
            raise ValueError(f"{name} must be strictly in (0, 1)")
    # 1.0 explicitly disables the optional uncertainty filter in Zhang V291:
    # every valid DS mass has 0<=m(U)<=1.  V290 and all earlier YAMLs remain
    # unchanged; no risk of silently changing those historical experiments.
    if (type(self.ds_uncertainty_ceiling) not in (int,float)
            or not math.isfinite(self.ds_uncertainty_ceiling)
            or not 0.0 < self.ds_uncertainty_ceiling <= 1.0):
        raise ValueError('ds_uncertainty_ceiling must lie in (0,1]')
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
    for key,value in (('pa_static_w',self.pa_static_w),('pa_slope',self.pa_slope)):
        if type(value) not in (int,float) or not math.isfinite(value) or value<0.0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if type(self.energy_full_step_preflight) is not bool:
        raise ValueError("energy_full_step_preflight must be bool")
    if self.energy_full_step_preflight and not hasattr(self, "strict_braking_terminate"):
        raise ValueError("full-step energy preflight requires the Warp V80 runtime")
    if (type(self.blackout_theta_f_s) not in (int,float) or not math.isfinite(self.blackout_theta_f_s) or self.blackout_theta_f_s<=0.0):
        raise ValueError('blackout_theta_f_s must be finite positive')
    if (type(self.w_blackout_aoi_v395) not in (int,float) or not math.isfinite(self.w_blackout_aoi_v395) or self.w_blackout_aoi_v395<0.0):
        raise ValueError('w_blackout_aoi_v395 must be finite nonnegative')
    if type(self.static_raw_count) is not bool:
        raise ValueError("static_raw_count must be boolean")
    if (type(self.sensor_revisit_cooldown_steps) is not int or
            not 0 <= self.sensor_revisit_cooldown_steps <= self.horizon):
        raise ValueError('GPU sensor cooldown must lie in [0, horizon]')
    if not self.static_raw_count and self.ds_aoi_eta == 0.0:
        raise ValueError("UQ8.8 mode requires positive ds_aoi_eta; use raw counts when eta=0")



def from_scenario_v79(cls, scenario, *, envs: int = 4, device: str = "cpu", seed: int = 44, **overrides) -> "GPUWorldV79Params":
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
        allowed_counts = ((30, 15, 7), (30, 20, 7), (40, 20, 7), (15, 10, 3), (25, 15, 5)) if scenario.scene_v240 else ((25, 10, 5),)
        if ((scenario.num_targets, scenario.num_buildings, scenario.num_blackouts) not in allowed_counts
                or (scenario.gcs_x_m, scenario.gcs_y_m, scenario.gcs_z_m) != (0., 0., 0.)):
            raise ValueError(f"V240/V230 geometry requires counts in {allowed_counts} and GCS=(0,0,0)")
    elif (scenario.num_targets != 15 or scenario.num_buildings != 5 or scenario.num_blackouts != 2
          or (scenario.gcs_x_m, scenario.gcs_y_m, scenario.gcs_z_m) != (50.0, 50.0, 15.0)):
        raise ValueError("Non-V230 V157 num_targets/geometry/GCS must remain frozen")
    # Fail closed: the GPU kernels are not general-purpose interpreters of EnvConfigV54.
    # Quietly accepting an unsupported YAML knob silently changes the scientific experiment.
    required_exact = {
        "dt_s": 1.0,
        "obs_map_side": 10, "obs_pool_mode": "semantic",
        "ds_fusion_mode": "sum", "evidence_calibration": "paper_fixed",
        "safety_mode": "kinematic_shield", "enable_3d_sensing_occlusion": True,
        "enable_accel_energy": False, "network_substeps": 1,
        "coalesce_duplicate_queue": False, "reward_scale_mode": "raw",
        "aoi_reward_mode": "exponential", "battery_termination_mode": "all_depleted",
        "safety_failure_terminate": True, "w_p2p": 0.0,
        "scale_obstacles_with_map": True,
        "peer_reward_mode": "info_gain",
        "target_min_separation_m": 0.0,
        "mac_difs_us": 50, "mac_sifs_us": 10, "mac_slot_us": 20,
        "mac_cw_min": 31, "mac_max_retries": 5, "mac_ack_timeout_us": 180,
    }
    if scenario.sensor_fov_half_angle_deg is None:
        required_exact["fov_radius_m"] = 50.0  # preserve legacy GPU fixed-radius contract
    elif not scenario.scene_v240 or scenario.fov_radius_m > 250.0:
        raise ValueError("Formula-derived FoV requires V240 scene and radius <=250m")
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
        rect_building_height_m=float(scenario.rect_building_height_m),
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
        fov_radius_m=float(scenario.fov_radius_m),
        v_max_mps=float(scenario.v_max_mps),
        a_max_mps2=float(scenario.a_max_mps2),
        uav_safe_distance_m=float(scenario.uav_safe_distance_m),
        energy_full_step_preflight=bool(scenario.energy_full_step_preflight),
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
