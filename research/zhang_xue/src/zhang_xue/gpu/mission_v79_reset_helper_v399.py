"""V399 selective world reset lifecycle; extracted to obey <=500 LOC governance.

Implementation moved mechanically from GPUWorldV79._reset_with_device_mask; uses
world instance methods so kernels and update order remain unchanged.
"""
import math


def reset_with_device_mask_v399(self,done_wp):
    from zhang_xue.gpu.kernels.mission_v79_reset_obs import (
        _finalize_reset_v79, _reset_world_v79, _clear_masked_diagnostics_v79, step_v67_masked,
    )
    from zhang_xue.gpu.kernels.reset_v67 import reset_cells_v67, reset_world_v67
    from zhang_xue.gpu.kernels.mission_v93_validation import (
        prepare_reset_masks_v248, finish_reset_outcomes_v246, reject_mac_overflow_v248,
    )
    w = self.buffers
    n = self.network
    from zhang_xue.gpu.kernels.diagnostic_reset_v383 import clear_step_scratch_v395, clear_masked_blocked_v399
    clear_step_scratch_v395(self,done_wp)
    from zhang_xue.gpu.kernels.diagnostic_reset_v383 import reset_observation_rows_v414
    self._launch(reset_observation_rows_v414,(self.envs,6),[done_wp,w['obs'],w['mask']])
    self._launch(clear_masked_blocked_v399,self.envs,[done_wp,w['step_blocked']])
    from zhang_xue.gpu.kernels.blackout_aoi_v395 import reset_blackout_aoi_v395
    self._launch(reset_blackout_aoi_v395,(self.envs,6),[
        done_wp,w['blackout_aoi_steps'],w['blackout_staleness_norm']])
    if "zhang_violations" in w:
        from zhang_xue.gpu.kernels.diagnostic_reset_v383 import clear_violations_v383
        self._launch(clear_violations_v383,(self.envs,3),[done_wp,w["zhang_violations"]])
    from zhang_xue.gpu.kernels.diagnostic_reset_v383 import clear_float_rows_v388,clear_byte_rows_v388
    for key in ("battery_pre_motion_v384","step_radio_energy_j","step_radio_req_j","step_listen_req_j","step_retired_writeoff_j","preflight_retire_v383"):
        if key in w:
            kernel=clear_byte_rows_v388 if key=="preflight_retire_v383" else clear_float_rows_v388
            self._launch(kernel,(self.envs,w[key].shape[1]),[done_wp,w[key]])
    rec_v313 = 0 if getattr(self, '_suppress_v313_record_once', False) else 1
    self._launch(reset_world_v67, self.envs, [n.state, n.dims, done_wp, int(self.params.seed), rec_v313])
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
    # D1-13: reserve a dedicated ephemeral reset mask so a sibling world's
    # public post_step_blocked is NOT overwritten by another world's reset.
    # Keep it outside world.buffers: checkpoint world_arrays excludes it.
    if not hasattr(self, "_reset_refresh_blocked_scratch"):
        from zhang_xue.gpu.state_v67 import wp
        self._reset_refresh_blocked_scratch = wp.zeros(
            (self.envs,), dtype=wp.uint8, device=self.device)
    refresh_blocked = self._reset_refresh_blocked_scratch
    self._launch(prepare_reset_masks_v248, self.envs, [
        done_wp, w["failed"], w["warmup_mask"], refresh_blocked,
    ])
    self._update_phy(refresh_blocked)
    self._capture_hello_offers(refresh_blocked)
    self._launch(step_v67_masked, self.envs, [
        n.state, n.dims, w["warmup_mask"], 600_000, int(self.params.max_events),
        float(self.params.tx_power_w), float(self.cca_w),
        float(self.params.noise_power_w), float(self.snr_lin),
    ])
    self._launch(reject_mac_overflow_v248, self.envs, [
        n.data["overflow"], refresh_blocked, w["failed"], w["safety_reason"],
    ])
    self._launch(prepare_reset_masks_v248, self.envs, [
        done_wp, w["failed"], w["warmup_mask"], refresh_blocked,
    ])
    self._launch(_finalize_reset_v79, self.envs, [n.state, w["warmup_mask"]])
    # Consume the reset selection before finish overwrites an aliased done.
    from zhang_xue.gpu.kernels.diagnostic_reset_v383 import sync_reset_locks_v414
    self._launch(sync_reset_locks_v414,self.envs,[
        done_wp,w['failed'],w['step_blocked'],w['post_step_blocked']])
    self._launch(finish_reset_outcomes_v246, self.envs, [
        done_wp, w["failed"], w["done"], w["terminated"], w["safety_reason"],
        w["termination_reason"], w["reward"], w["reward_components"], w["v215_disk_penalty"],
        float(self.params.safety_failure_penalty),
    ])
    self._observe(refresh_blocked)
    return w["obs"], w["mask"]

