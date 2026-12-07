"""V80 GPU-vectorized Warp UAV Mission Runtime with Feasible Kinematic Safety Shield.

Extends `WarpParallelMissionV79` (preserving 100% V79 test compatibility) by swapping only
the motion/safety kernel to `_candidate_v80` + `_move_v80` (66-candidate acceleration-disk
projection + 3-sweep coordinate descent + CPU-parity physical collision detector).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

from zhang_xue.gpu.mission_v79 import GPUWorldV79Params, WarpParallelMissionV79
from zhang_xue.gpu.state_v67 import wp


@dataclass
class GPUWorldV80Params(GPUWorldV79Params):
    dt_s: float = 1.0
    strict_braking_terminate: bool = False  # False = CPU trajectory_safety_violations parity
    zhang_force_action: bool = False  # V283 Eq.(1): two 2D force controls, m=1, Fmax=m*a_max
    zhang_reward_no_shield: bool = False  # V284 Zhang Eq29-32 soft penalties
    swept_penalty_optin: bool = False  # V306: optional continuous swept-path diagnostic, not Zhang baseline


    def validate(self) -> None:
        super().validate()
        if type(self.strict_braking_terminate) is not bool:
            raise ValueError("strict_braking_terminate must be bool")
        if type(self.zhang_force_action) is not bool:
            raise ValueError("zhang_force_action must be bool")
        if type(self.zhang_reward_no_shield) is not bool:
            raise ValueError("zhang_reward_no_shield must be bool")
        if type(self.swept_penalty_optin) is not bool:
            raise ValueError("swept_penalty_optin must be bool")
        if self.swept_penalty_optin and not self.zhang_reward_no_shield:
            raise ValueError("swept_penalty_optin requires Zhang no-shield reward")
        if self.zhang_reward_no_shield and not self.zhang_force_action:
            raise ValueError("Zhang force action is required for V284 no shield")
        if self.zhang_reward_no_shield and self.strict_braking_terminate:
            raise ValueError("Zhang no-shield reward requires strict_braking_terminate=False")
        # V79 fixed MAC duration, sensing sampling and physical shield assume dt=1s.
        # Reject alternative dt instead of silently simulating a different experiment.
        if type(self.dt_s) not in (int, float) or not math.isfinite(self.dt_s) or abs(self.dt_s - 1.0) > 1.0e-12:
            raise ValueError("V80 Warp runtime requires dt_s=1.0; MAC and safety kernels use a 1s tick")


class WarpParallelMissionV80(WarpParallelMissionV79):
    """V80 Warp GPU runtime with feasible lateral evasion + 3-sweep coordinate descent shield."""

    def __init__(self, params: GPUWorldV80Params):
        super().__init__(params)
        if params.zhang_reward_no_shield:
            self.buffers["zhang_violations"]=wp.zeros((self.envs,3),dtype=wp.int32,device=self.device)
        if params.energy_full_step_preflight:
            from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
            self.full_step_reserve_j = steady_full_step_reserve_j(params.v_max_mps, params.dt_s, params.tx_power_w)

    def step(self, continuous, discrete):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67_unfailed, inject_v67_unfailed, resolve_compact3_v67_unfailed
        from zhang_xue.gpu.kernels.mission_v79_kernels import _reward_v79, _sense_visible_v79, _sense_visible_v249
        from zhang_xue.gpu.kernels.mission_v80_shield import (
            _candidate_v80_unfailed, _move_v80_open, _v215_post_reward_disk_excess_open,
        )
        from zhang_xue.gpu.kernels.mission_v93_validation import (
            finalize_rejected_v248, validate_actions_v246, post_step_mask_v246, reject_mac_overflow_v248,
        )

        w = self.buffers
        n = self.network
        p = self.params
        if tuple(continuous.shape) != (self.envs, 6, 2) or tuple(discrete.shape) != (self.envs, 6):
            raise ValueError("act shape should be (E,6,2) and (E,6)")
        # Reject invalid host-side ablation settings before any device mutation.
        # Raw proposed action stays in replay; algorithm bytes unchanged.
        mode_text=os.environ.get("UAV_V215_DISK_MODE","0")
        if mode_text not in ("0","1","2","3"):
            raise ValueError("UAV_V215_DISK_MODE must be 0/1/2/3")
        disk_mode=int(mode_text)
        try:
            disk_weight = float(os.environ.get("UAV_V215_DISK_PENALTY_WEIGHT", "0"))
        except ValueError as exc:
            raise ValueError("Invalid V215 penalty weight") from exc
        squared_text=os.environ.get("UAV_V215_DISK_PENALTY_SQUARED","0")
        if not (0.0 <= disk_weight <= 2.0) or not math.isfinite(disk_weight):
            raise ValueError("Invalid V215 penalty weight")
        if squared_text not in ("0","1"):
            raise ValueError("Invalid V215 penalty form")
        if disk_mode and disk_weight:
            raise ValueError("V215 do not conflate bijective decoder with radial penalty")
        accel_mode_text=os.environ.get("UAV_V218_ACCEL_MODE","0")
        if accel_mode_text not in ("0","1","2"):
            raise ValueError("UAV_V218_ACCEL_MODE must be 0=V157, 1=elliptical delta-v, 2=Shirley-Chiu delta-v")
        accel_mode=int(accel_mode_text)
        if p.zhang_force_action:
            if accel_mode or disk_mode or disk_weight:
                raise ValueError("Zhang force action cannot combine with V218 acceleration / V215 action decoding")
            accel_mode=3
        if accel_mode and (disk_mode != 0 or disk_weight != 0):
            raise ValueError("V218 acceleration space cannot combine with V215 projection or reward penalty")
        self._launch(validate_actions_v246, self.envs, [
            continuous, discrete, w["failed"], w["safety_reason"], w["done"], w["step_blocked"],
        ])
        if p.energy_full_step_preflight:
            from zhang_xue.gpu.kernels.mission_energy_v252 import commit_retirement_v252, mute_unfunded_v252
            self._launch(mute_unfunded_v252, self.envs, [
                n.state, w["battery"], w["step_blocked"], self.full_step_reserve_j,
            ])
        self._launch(compute_dirty_dest_v67_unfailed, (self.envs, 6, 7), [n.state, n.dims, w["step_blocked"]])
        self._launch(resolve_compact3_v67_unfailed, (self.envs, 6), [n.state, n.dims, discrete, w["pos_xy"], n._dest_buf, w["step_blocked"], w["mask"]])
        self._launch(inject_v67_unfailed, (self.envs, 6), [n.state, n.dims, n._dest_buf, w["step_blocked"]])
        self._capture_hello_offers(w["step_blocked"])
        n.step(
            duration_us=1_000_000, max_events=p.max_events, tx_power_w=p.tx_power_w,
            cca_threshold_w=self.cca_w, noise_w=p.noise_power_w, snr_threshold=self.snr_lin,
            check_host_guards=False, failed=w["step_blocked"],
        )
        # A partial MAC window is invalid. Keep the sticky overflow visible to
        # callers; do not commit physics, sensor samples, or logical time.
        self._launch(reject_mac_overflow_v248, self.envs, [
            n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
        ])
        if p.energy_full_step_preflight:
            self._launch(commit_retirement_v252, (self.envs, 6), [
                w["battery"], w["battery_comp"], w["step_blocked"], self.full_step_reserve_j,
            ])
        self._launch(_candidate_v80_unfailed, (self.envs, 6), [
            continuous, w["velocities"], w["candidates"],
            float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2),
            disk_mode, accel_mode, w["step_blocked"],
        ])
        if p.zhang_reward_no_shield:
            from zhang_xue.gpu.zhang_no_shield_v284 import _move_nominal_force_v284
            self._launch(_move_nominal_force_v284,self.envs,[
                w["positions"],w["velocities"],w["candidates"],w["v_safe"],w["pos_xy"],
                w["battery"],w["battery_comp"],n.state,w["failed"],w["unsafe_mask"],
                w["intervention"],w["step_blocked"],float(p.dt_s),float(self.pa_dc_w),
            ])
        else:
            self._launch(_move_v80_open, self.envs, [
                w["positions"], w["velocities"], w["candidates"], w["v_safe"], w["pos_xy"],
                w["battery"], w["battery_comp"], self.build_wp, len(self.buildings), int(self.b_stride), n.state, w["failed"],
                w["safety_reason"], w["unsafe_mask"], w["intervention"],
                float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2),
                float(p.uav_safe_distance_m), float(self.pa_dc_w),
                int(p.strict_braking_terminate), w["step_blocked"],
            ])
        self._launch(post_step_mask_v246, self.envs, [w["step_blocked"], w["failed"], w["post_step_blocked"]])
        self._update_phy(w["post_step_blocked"])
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
            sense_args.append(float(p.fov_radius_m))
        self._launch(sense_kernel, (self.envs, 6), sense_args)
        self._launch(finalize_rejected_v248, self.envs, [
            w["safety_reason"], w["reward"], w["reward_components"],
            w["terminated"], w["truncated"], w["done"], w["termination_reason"],
            w["v215_disk_penalty"], w["intervention"], w["unsafe_mask"],
            float(p.safety_failure_penalty),
        ])
        self._launch(_reward_v79, self.envs, [
            n.state, w["truth"], w["team_u_prev"], w["gcs_tp"], w["gcs_tp_active"], w["gcs_tp_drops"],
            w["gcs_fp"], w["gcs_fp_ever"],
            w["battery"], w["episode_step"], w["failed"], w["intervention"], w["reward"],
            w["reward_components"], w["terminated"], w["truncated"], w["done"], w["termination_reason"],
            self.logmf, self.logme, float(p.ds_aoi_eta), int(p.static_raw_count),
            float(p.confirm_th),
            float(p.ds_uncertainty_ceiling), float(p.r_tp), float(p.r_fp), float(p.fp_hold),
            int(p.enable_fp_unlatch), float(p.safety_failure_penalty), float(p.w_aoi),
            float(p.w_loc_team), float(p.w_blocked_motion), float(p.lambda_b),
            float(p.continuous_aoi_penalty_w), float(p.t_ref_s), int(p.horizon),
            int(p.shared_coverage_reward), {"ds_ignorance": 0, "deng_entropy": 1, "first_visit": 2}[p.exploration_reward_mode],
            int(p.num_targets),
        ])
        if p.zhang_reward_no_shield:
            from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284
            self._launch(_zhang_penalty_v284,self.envs,[
                w["positions"],w["battery"],self.build_wp,len(self.buildings),int(self.b_stride),
                float(p.uav_safe_distance_m),w["reward"],w["reward_components"],w["safety_reason"],
                w["zhang_violations"],w["step_blocked"],30.0,20.0,
            ])
            if p.swept_penalty_optin:
                from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
                self._launch(_extra_swept_penalty_v306, self.envs, [
                    w["positions"],w["velocities"],w["battery"],
                    self.build_wp,len(self.buildings),int(self.b_stride),
                    float(p.uav_safe_distance_m),float(p.dt_s),
                    w["reward"],w["reward_components"],w["safety_reason"],
                    w["zhang_violations"],w["step_blocked"],30.0,
                ])
        if disk_weight > 0:
            self._launch(_v215_post_reward_disk_excess_open,self.envs,[
                continuous,w["reward"],w["reward_components"],w["v215_disk_penalty"],
                disk_weight,int(squared_text),w["step_blocked"],
            ])
        self._observe(w["post_step_blocked"])
        return w["obs"], w["mask"], w["reward"], w["terminated"], w["truncated"], w["done"]
