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
    zhang_padding_margin_m: float = 200.0  # Zhang finite padding outside active AoI
    zhang_omega3: float = 30.0  # Zhang collision weight
    zhang_omega4: float = 20.0  # Zhang out-of-bounds weight
    accel_energy_optin_v393: bool = False  # V393 only: CPU parity acceleration-aware Zeng Eq69+kinetic
    swept_penalty_optin: bool = False  # V306: optional continuous swept-path diagnostic, not Zhang baseline
    source_dynamic_phy_v330: bool = False  # 10ms moving PHY ablation, NOT exact SimPy
    allow_unverified_cuda_v330: bool = False  # explicit, opt-in CUDA experiment; NOT parity proven
    neighbor82_v377: bool = False  # New 82B HELLO, one-hop RX-only Neighbor Table, NOT DSDV DV
    zhang_once_per_cell_v387: bool = True  # no oscillation farming by default
    zhang_require_truth_v395: bool = True  # discovery cannot reward false alarms
    enforce_xue_blackout_c3_v395: bool = True  # no local-only confirmation while disconnected
    network_information_gain_reward_v387: bool = False  # V387 opt-in GCS high-watermark DS shaping (not Zhang)
    hello90_only_v369: bool = False  # Opt-in 90B DSDV airtime, NO pose/velocity fields; 95D adapter independent
    hello_power_control_v337: bool = False  # opt-in HELLO per-UAV power learning; original V336 unaffected
    data_power_control_v343: bool = False  # opt-in DATA only, separate from HELLO/ACK
    radio_listen_energy_v345: bool = False  # hardware calibrated if used; default OFF
    ack_power_w_v373: float = 0.1  # V373 opt-in fixed RF for both DSDV hop and E2E ACK
    gcs_hello_power_w_v373: float = 0.1  # opt-in GCS DSDV HELLO RF
    radio_idle_power_w_v345: float = 0.0  # listening/CCA when not TX
    radio_rx_power_w_v345: float = 0.0  # absolute power on successfully decoded RX


    def validate(self) -> None:
        super().validate()
        if type(self.strict_braking_terminate) is not bool:
            raise ValueError("strict_braking_terminate must be bool")
        if type(self.zhang_force_action) is not bool:
            raise ValueError("zhang_force_action must be bool")
        if type(self.accel_energy_optin_v393) is not bool:
            raise ValueError('accel_energy_optin_v393 must be bool')
        if self.accel_energy_optin_v393 and not self.zhang_reward_no_shield:
            raise ValueError('accel_energy_optin_v393 currently requires Zhang no-shield movement')
        if type(self.zhang_reward_no_shield) is not bool:
            raise ValueError("zhang_reward_no_shield must be bool")
        if any(type(w) not in (int,float) or not math.isfinite(w) or w<0.0
               for w in (self.zhang_omega3,self.zhang_omega4)):
            raise ValueError('zhang_omega3 / zhang_omega4 must be finite nonnegative')
        if (type(self.zhang_padding_margin_m) not in (float,int) or
                not math.isfinite(self.zhang_padding_margin_m) or self.zhang_padding_margin_m < 0.0):
            raise ValueError('zhang_padding_margin_m must be finite nonnegative')
        if type(self.swept_penalty_optin) is not bool:
            raise ValueError("swept_penalty_optin must be bool")
        if type(self.zhang_once_per_cell_v387) is not bool:
            raise ValueError('zhang_once_per_cell_v387 must be bool')
        if type(self.zhang_require_truth_v395) is not bool or type(self.enforce_xue_blackout_c3_v395) is not bool:
            raise ValueError('Zhang truth/Xue C3 flags must be bool')
        if type(self.network_information_gain_reward_v387) is not bool:
            raise ValueError('network_information_gain_reward_v387 must be bool')
        if type(self.neighbor82_v377) is not bool:
            raise ValueError("V377 neighbor82_v377 must be bool")
        if self.neighbor82_v377 and (
                self.hello90_only_v369 or not self.obs_schema_v2 or
                self.routing_profile != 'neighbor82' or
                not self.hello_power_control_v337 or
                self.source_dynamic_phy_v330):
            raise ValueError("V377 neighbor82 requires routing_profile=neighbor82, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
        if type(self.hello90_only_v369) is not bool:
            raise ValueError('V369 HELLO90 switch must be boolean')
        if self.hello90_only_v369 and (
            not self.obs_schema_v2 or self.routing_profile != 'dsdv' or
            not self.hello_power_control_v337
        ):
            raise ValueError('V369 HELLO90 requires DSDV and 95D network-actor opt-in')
        if type(self.hello_power_control_v337) is not bool:
            raise ValueError('V337 HELLO power switch must be boolean')
        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.source_dynamic_phy_v330 or self.tx_power_w!=0.1):
            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82), 0.1W reference and V330 disabled')
        if (type(self.ack_power_w_v373) not in (float,int) or
            not math.isfinite(self.ack_power_w_v373) or
            not 0.025 <= self.ack_power_w_v373 <= 0.5):
            raise ValueError('V373 ack_power_w_v373 must be in [0.025,0.5] W')
        if self.ack_power_w_v373 != 0.1 and (
            not self.hello_power_control_v337 or
            not self.data_power_control_v343 or
            self.source_dynamic_phy_v330):
            raise ValueError('V373 ACK opt-in requires HELLO/DATA power controls, no moving PHY')
        if (type(self.gcs_hello_power_w_v373) not in (float,int) or
            not math.isfinite(self.gcs_hello_power_w_v373) or
            not 0.025<=self.gcs_hello_power_w_v373<=0.5):
            raise ValueError('V373 GCS HELLO power must be in [0.025,0.5] W')
        if self.gcs_hello_power_w_v373!=.1 and (
            not self.hello_power_control_v337 or
            self.source_dynamic_phy_v330):
            raise ValueError('V373 GCS HELLO opt-in requires Neighbor82/DSDV RF control')
        if type(self.radio_listen_energy_v345) is not bool:
            raise ValueError("V345 radio listen switch must be boolean")
        if self.radio_listen_energy_v345:
            if not self.data_power_control_v343:
                raise ValueError("V345 radio listen model requires V343 DATA power opt-in")
            if (not math.isfinite(self.radio_idle_power_w_v345) or
                not math.isfinite(self.radio_rx_power_w_v345) or
                self.radio_idle_power_w_v345<0 or
                self.radio_rx_power_w_v345<self.radio_idle_power_w_v345):
                raise ValueError("V345 radio RX power must be finite >= idle power >= 0")
        if type(self.data_power_control_v343) is not bool:
            raise ValueError("V343 DATA power switch must be boolean")
        if self.data_power_control_v343 and not self.hello_power_control_v337:
            raise ValueError("V343 DATA power requires V337 HELLO control")
        if type(self.source_dynamic_phy_v330) is not bool:
            raise ValueError("source_dynamic_phy_v330 must be bool")
        if type(self.allow_unverified_cuda_v330) is not bool:
            raise ValueError('allow_unverified_cuda_v330 must be bool')
        if self.source_dynamic_phy_v330 and self.device != 'cpu' and not self.allow_unverified_cuda_v330:
            raise ValueError('V330 moving PHY requires allow_unverified_cuda_v330=True until CUDA parity passes')
        if self.source_dynamic_phy_v330 and (
            not self.zhang_reward_no_shield or
            self.routing_profile != "dsdv" or self.obstacle_model != "uavnetsim_a2a"
        ):
            raise ValueError("V330 moving PHY requires Zhang no-shield, UavNetSim A2A and DSDV")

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
        # Explicit CPU test flag. The existing V313/V329 production profile
        # remains unchanged without this opt-in; refuse accidental GPU runs.
        dynamic_flag=os.environ.get("UAV_V330_DYNAMIC_PHY_CPU", "0")
        if dynamic_flag not in ("0", "1"):
            raise ValueError("UAV_V330_DYNAMIC_PHY_CPU must be 0 or 1")
        if dynamic_flag == "1":
            from dataclasses import replace
            params=replace(params, source_dynamic_phy_v330=True)
        from zhang_xue.gpu.mission_v80_runtime_env_v395 import resolve_motion_ablation_v395
        # New Neighbor82 production contract is immutable for replay/manifest.
        # Frozen pre-V377 research ablations retain their historical ability
        # to set motion environment flags between construction and step().
        self._motion_ablation_frozen_v395=bool(params.neighbor82_v377)
        self._motion_ablation_v80=(resolve_motion_ablation_v395(params.zhang_force_action)
             if self._motion_ablation_frozen_v395 else None)
        super().__init__(params)

    def _configure_before_initial_reset(self) -> None:
        super()._configure_before_initial_reset()
        params=self.params
        if params.hello_power_control_v337:
            self.network.dims.hello_power_control=1
        if params.data_power_control_v343:
            self.network.dims.data_power_control=1
        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
        self.network.dims.gcs_hello_tx_power_w = float(params.gcs_hello_power_w_v373)
        if params.radio_listen_energy_v345:
            self.network.dims.radio_listen_energy=1
        if params.source_dynamic_phy_v330:
            # CPU-only independent A2A snapshot cache, per directed link.
            # Episode identity makes masked selective resets safe.
            self._v330_events_start=wp.zeros((self.envs,),dtype=wp.int32,device=self.device)
            self._v330_scratch_gain=wp.zeros((self.envs,self.network.radio_n,self.network.radio_n),dtype=wp.float32,device=self.device)
            self._v330_last_sample_us=wp.full((self.envs,self.network.radio_n,self.network.radio_n),-1,dtype=wp.int32,device=self.device)
            self._v330_last_episode=wp.full((self.envs,self.network.radio_n,self.network.radio_n),-1,dtype=wp.int32,device=self.device)
            self._v330_last_tx=wp.zeros((self.envs,self.network.radio_n,self.network.radio_n,3),dtype=wp.float32,device=self.device)
            self._v330_last_rx=wp.zeros((self.envs,self.network.radio_n,self.network.radio_n,3),dtype=wp.float32,device=self.device)
        if params.zhang_reward_no_shield:
            self.buffers["zhang_violations"]=wp.zeros((self.envs,3),dtype=wp.int32,device=self.device)
            # The UAV may spend its last available joules DURING this tick.
            # Snapshot after RF, before propulsion: violations and sensing
            # represent that final executed movement instead of erasing it.
            self.buffers["battery_pre_motion_v384"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
            self.buffers["pos_prev_xy"]=wp.zeros((self.envs,6,2),dtype=wp.float32,device=self.device)
        self._actual_radio_v383=bool(params.hello_power_control_v337 or params.data_power_control_v343 or params.radio_listen_energy_v345 or params.ack_power_w_v373!=0.1)
        self.buffers["step_radio_energy_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["step_radio_req_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["step_listen_req_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["preflight_retire_v383"]=wp.zeros((self.envs,6),dtype=wp.uint8,device=self.device)
        self.buffers["step_retired_writeoff_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        if params.energy_full_step_preflight:
            from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
            from zhang_xue.mobility.rotary_energy import (
                steady_full_step_reserve_j,accel_full_step_reserve_v393_j,
            )
            maximum_rf_w=(0.5 if (params.hello_power_control_v337
                              or params.data_power_control_v343
                              or self.network.dims.ack_power_control_v392!=0)
                          else max(float(params.tx_power_w),float(params.ack_power_w_v373)))
            max_tx_dc_w=self.pa_static_w+self.pa_slope*maximum_rf_w
            base_radio_w=(max(max_tx_dc_w,float(params.radio_rx_power_w_v345))
                         if params.radio_listen_energy_v345 else max_tx_dc_w)
            # D5-17: the sidecar scheduling capacity, not n_radio - 1,
            # bounds concurrently overlapping ACK transmission demand.
            ack_streams=SOURCE_PHY_ACK_CAP
            extra_ack_w=(ack_streams*max_tx_dc_w if self.network.dims.route_mode==2 else 0.0)
            radio_bound_w=base_radio_w+extra_ack_w
            if params.accel_energy_optin_v393:
                self.full_step_reserve_j=accel_full_step_reserve_v393_j(
                    params.v_max_mps,params.a_max_mps2,params.dt_s,maximum_rf_w,
                    radio_power_w=radio_bound_w)
            else:
                self.full_step_reserve_j=steady_full_step_reserve_j(
                    params.v_max_mps,params.dt_s,maximum_rf_w,
                    radio_power_w=radio_bound_w)
            self.full_step_reserve_j*=1.0+1.0e-5  # inherited FP32 safety margin

    def _capture_hello_offers(self,failed=None):
        if self.params.gcs_hello_power_w_v373 != 0.1:
            from zhang_xue.gpu.kernels.gcs_hello_power_v373 import set_gcs_hello_power_v373
            self._launch(set_gcs_hello_power_v373,self.envs,[
                self.network.state,self.network.dims,
                failed if failed is not None else self.buffers["step_blocked"],
                float(self.params.gcs_hello_power_w_v373)])
        return super()._capture_hello_offers(failed)

    def _network_moving_phy_v330(self):
        """10ms interpolated PHY windows on the same no-shield candidate motion.

        The source resolves snapshots at receive/CCA query event timestamps;
        this 10ms approximation cannot claim bit-level source-equivalence.
        """
        from zhang_xue.gpu.kernels.phy_motion_v330 import (
            predict_rf_pose_clamped_v396, capture_predicted_hello_v330,
            apply_source_snapshot_policy_v330,
        )
        from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_unfailed
        w, n, p = self.buffers, self.network, self.params
        # Preserve cumulative event_count (used by stats); the snapshot is
        # only the budget origin for THIS one-second moving-PHY mission step.
        wp.copy(self._v330_events_start, n.data['event_count'])
        for slice_index in range(100):
            self._launch(predict_rf_pose_clamped_v396, (self.envs, n.radio_n), [
                w["positions"], w["candidates"], w["battery"], w["step_blocked"],
                w["rf_positions"], n.state,
                float(slice_index / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
                float(n.grid_w*50.0), int(0 if p.zhang_reward_no_shield else 1),
            ])
            self._launch(compute_channel_gain_v67_unfailed, (self.envs, n.radio_n), [
                w["rf_positions"], n.data["radio_alive"],
                self.build_wp, self.blackout_wp, self._v330_scratch_gain, n.radio_n,
                len(self.buildings), len(self.blackouts), self.blackout_r,
                20, 50.0, self.obstacle_model_id, float(p.per_building_loss_db),
                int(self.b_stride), int(self.bo_stride), int(p.blackout_shape_id),
                w["step_blocked"],
            ])
            self._launch(apply_source_snapshot_policy_v330,(self.envs,n.radio_n,n.radio_n),[
                n.state, w["rf_positions"], self._v330_scratch_gain,
                self._v330_last_sample_us, self._v330_last_episode,
                self._v330_last_tx, self._v330_last_rx, w["step_blocked"],
            ])
            if p.obs_schema_v2:
                self._launch(capture_predicted_hello_v330, (self.envs, n.radio_n), [
                    n.state, w["rf_positions"], w["candidates"], w["step_blocked"],
                ])
            n.step(
                duration_us=10_000, max_events=p.max_events,
                tx_power_w=p.tx_power_w, cca_threshold_w=self.cca_w,
                noise_w=p.noise_power_w, snr_threshold=self.snr_lin,
                check_host_guards=False, failed=w["step_blocked"],
                clear_accumulators=(slice_index == 0),
                event_budget_baseline=self._v330_events_start,
            )

    # V341 opt-in extension points: source-compatible V80 behavior by default.
    # Experimental worlds may validate eight application destination IDs and
    # resolve them through local DSDV/decoded-HELLO masks without forking this
    # 220-line physics/sensing/reward step or silently altering V336.
    def _validate_application_actions(self, continuous, discrete):
        from zhang_xue.gpu.kernels.mission_v93_validation import validate_actions_v246
        w=self.buffers
        self._launch(validate_actions_v246, self.envs, [
            continuous,discrete,w["failed"],w["safety_reason"],w["done"],w["step_blocked"],
        ])

    def _resolve_application_destination(self, discrete):
        from zhang_xue.gpu.kernels.inject_v67 import resolve_compact3_v67_unfailed
        w=self.buffers;n=self.network
        self._launch(resolve_compact3_v67_unfailed,(self.envs,6),[
            n.state,n.dims,discrete,w["pos_xy"],n._dest_buf,w["step_blocked"],w["mask"],
        ])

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
        # Frozen at World creation for deterministic replay/checkpoint/resume.
        if self._motion_ablation_frozen_v395:
            ablation=self._motion_ablation_v80
        else:
            from zhang_xue.gpu.mission_v80_runtime_env_v395 import resolve_motion_ablation_v395
            ablation=resolve_motion_ablation_v395(p.zhang_force_action)
        disk_mode=ablation['disk_mode']
        disk_weight=ablation['disk_weight']
        squared_text=ablation['squared_text']
        accel_mode=ablation['accel_mode']
        self._validate_application_actions(continuous,discrete)
        if p.energy_full_step_preflight:
            from zhang_xue.gpu.kernels.mission_energy_v252 import mute_unfunded_v252
            from zhang_xue.gpu.kernels.energy_preflight_v383 import snapshot_preflight_v383, commit_retirement_v383
            self._launch(snapshot_preflight_v383,(self.envs,6),[
                w["battery"],w["step_blocked"],self.full_step_reserve_j,
                w["preflight_retire_v383"],w["step_retired_writeoff_j"],
            ])
            self._launch(mute_unfunded_v252, self.envs, [
                n.state, w["battery"], w["step_blocked"], self.full_step_reserve_j,
            ])
        self._launch(compute_dirty_dest_v67_unfailed, (self.envs, 6, 7), [n.state, n.dims, w["step_blocked"]])
        self._resolve_application_destination(discrete)
        self._launch(inject_v67_unfailed, (self.envs, 6), [n.state, n.dims, n._dest_buf, w["step_blocked"]])
        self._capture_hello_offers(w["step_blocked"])
        if p.source_dynamic_phy_v330:
            self._launch(_candidate_v80_unfailed, (self.envs, 6), [
                continuous, w["velocities"], w["candidates"],
                float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2),
                disk_mode, accel_mode, w["step_blocked"],
            ])
            self._network_moving_phy_v330()
        else:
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
        if self._actual_radio_v383:
            from zhang_xue.gpu.kernels.radio_energy_v383 import (
                validate_radio_energy_v383, commit_actual_radio_v383,
            )
            self._launch(validate_radio_energy_v383,(self.envs,6),[
                n.state,n.dims,w["battery"],w["step_blocked"],
                w["step_radio_req_j"],w["step_listen_req_j"],
                float(p.dt_s),float(self.pa_dc_w),
                float(p.radio_idle_power_w_v345),float(p.radio_rx_power_w_v345),
            ])
            self._launch(reject_mac_overflow_v248,self.envs,[
                n.data["overflow"],w["step_blocked"],w["failed"],w["safety_reason"],
            ])
            self._launch(commit_actual_radio_v383,(self.envs,6),[
                n.state,n.dims,w["battery"],w["battery_comp"],w["step_blocked"],
                w["step_radio_energy_j"],w["step_radio_req_j"],w["step_listen_req_j"],
            ])
        if p.energy_full_step_preflight:
            self._launch(commit_retirement_v383, (self.envs, 6), [
                w["battery"],w["battery_comp"],w["step_blocked"],
                w["preflight_retire_v383"],w["step_retired_writeoff_j"],
            ])
        if not p.source_dynamic_phy_v330:
            self._launch(_candidate_v80_unfailed, (self.envs, 6), [
                continuous, w["velocities"], w["candidates"],
                float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2),
                disk_mode, accel_mode, w["step_blocked"],
            ])
        if p.zhang_reward_no_shield:
            from zhang_xue.gpu.kernels.diagnostic_reset_v383 import copy_unblocked_rows_v395
            self._launch(copy_unblocked_rows_v395,(self.envs,6),[
                w["battery"],w["battery_pre_motion_v384"],w["step_blocked"]])
            from zhang_xue.gpu.zhang_no_shield_v284 import (
                _move_nominal_force_v284, _move_nominal_force_accel_v393)
            motion_kernel=(_move_nominal_force_accel_v393 if p.accel_energy_optin_v393
                           else _move_nominal_force_v284)
            self._launch(motion_kernel,self.envs,[
                w["positions"],w["velocities"],w["candidates"],w["v_safe"],w["pos_xy"],w["pos_prev_xy"],
                w["battery"],w["battery_comp"],n.state,w["failed"],w["unsafe_mask"],
                w["intervention"],w["step_blocked"],float(p.dt_s),float(p.zhang_padding_margin_m),
                float(0.0 if self._actual_radio_v383 else self.pa_dc_w),
            ])
        else:
            self._launch(_move_v80_open, self.envs, [
                w["positions"], w["velocities"], w["candidates"], w["v_safe"], w["pos_xy"],
                w["battery"], w["battery_comp"], self.build_wp, len(self.buildings), int(self.b_stride), n.state, w["failed"],
                w["safety_reason"], w["unsafe_mask"], w["intervention"],
                float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2),
                float(p.uav_safe_distance_m), float(0.0 if self._actual_radio_v383 else self.pa_dc_w),
                int(p.strict_braking_terminate), w["step_blocked"],
            ])
        self._launch(post_step_mask_v246, self.envs, [w["step_blocked"], w["failed"], w["post_step_blocked"]])
        if not p.source_dynamic_phy_v330:
            self._update_phy(w["post_step_blocked"])
        self._update_blackout_aoi_v395(w['post_step_blocked'])
        # In V330 the last link gain is an on-demand snapshot, not necessarily
        # the current position's gain. Recomputing here would silently override
        # the per-link 100ms/1m policy without changing its cached timestamp.
        sense_kernel = _sense_visible_v249 if p.scene_v240 else _sense_visible_v79
        if p.fov_radius_m != 50.0:
            from zhang_xue.gpu.kernels.sensing_v267 import _sense_visible_radius_v267
            sense_kernel = _sense_visible_radius_v267
        sense_args = [
            n.state, w["positions"], w["truth"], w["episode_step"], w["episode_id"],
            w["battery_pre_motion_v384"] if p.zhang_reward_no_shield else w["battery"],
            w["unsafe_mask"], w["post_step_blocked"], self.build_wp, len(self.buildings), int(self.b_stride),
            int(p.seed), float(p.pd), float(p.pf), float(p.ds_aoi_eta),
            int(p.static_raw_count), int(p.sensor_revisit_cooldown_steps),
        ]
        if p.fov_radius_m != 50.0:
            sense_args.extend([float(p.fov_radius_m),int(p.scene_v240)])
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
            int(p.zhang_max_fusion_v364),
        ])
        self._apply_blackout_penalty_v395(w['post_step_blocked'])
        if p.zhang_reward_no_shield:
            from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284
            self._launch(_zhang_penalty_v284,self.envs,[
                w["positions"],w["battery_pre_motion_v384"],self.build_wp,len(self.buildings),int(self.b_stride),
                float(p.uav_safe_distance_m),w["reward"],w["reward_components"],w["safety_reason"],
                w["zhang_violations"],w["step_blocked"],float(p.zhang_omega3),float(p.zhang_omega4),
            ])
            if p.swept_penalty_optin:
                from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
                self._launch(_extra_swept_penalty_v306, self.envs, [
                    w["positions"],w["pos_prev_xy"],w["battery_pre_motion_v384"],
                    self.build_wp,len(self.buildings),int(self.b_stride),
                    float(p.uav_safe_distance_m),
                    w["reward"],w["reward_components"],w["safety_reason"],
                    w["zhang_violations"],w["step_blocked"],float(p.zhang_omega3),
                ])
        if disk_weight > 0:
            self._launch(_v215_post_reward_disk_excess_open,self.envs,[
                continuous,w["battery"],w["reward"],w["reward_components"],w["v215_disk_penalty"],
                disk_weight,int(squared_text),w["step_blocked"],
            ])
        self._observe(w["post_step_blocked"])
        return w["obs"], w["mask"], w["reward"], w["terminated"], w["truncated"], w["done"]
