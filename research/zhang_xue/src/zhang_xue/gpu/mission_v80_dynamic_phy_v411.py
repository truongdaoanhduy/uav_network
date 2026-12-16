"""Sub-tick moving PHY for explicit Neighbor82 power-aware opt-in.

This is a 100ms snapshot approximation, NOT full SimPy per-request PHY event parity.
"""
from zhang_xue.gpu.state_v67 import wp


def run_network_moving_phy_v411(world):
    from zhang_xue.gpu.kernels.phy_motion_v330 import (
        predict_rf_pose_clamped_v396, predict_rf_pose_padding_v400,
        capture_predicted_hello_v330, apply_source_snapshot_policy_v330,
    )
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_unfailed
    w, n, p = world.buffers, world.network, world.params
    cell_size=float(getattr(world,"cell_size_m",50.0))
    # Preserve cumulative event_count (used by stats); the snapshot is
    # only the budget origin for THIS one-second moving-PHY mission step.
    wp.copy(world._v330_events_start, n.data['event_count'])
    n_slices=(p.dynamic_phy_slices_v411 if p.neighbor82_v377 else 100)
    for slice_index in range(n_slices):
        predictor=(predict_rf_pose_padding_v400 if p.zhang_reward_no_shield
                   else predict_rf_pose_clamped_v396)
        predictor_tail=([float(p.zhang_padding_margin_m)] if p.zhang_reward_no_shield else [int(1)])
        world._launch(predictor, (world.envs, n.radio_n), [
            w["positions"], w["candidates"], w["battery"], w["step_blocked"],
            w["rf_positions"], n.state,
            float(slice_index / float(n_slices)), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
            float(n.grid_w*cell_size), *predictor_tail,
        ])
        world._launch(compute_channel_gain_v67_unfailed, (world.envs, n.radio_n), [
            w["rf_positions"], n.data["radio_alive"],
            world.build_wp, world.blackout_wp, world._v330_scratch_gain, n.radio_n,
            len(world.buildings), len(world.blackouts), world.blackout_r,
            int(n.grid_w), cell_size, world.obstacle_model_id, float(p.per_building_loss_db),
            int(world.b_stride), int(world.bo_stride), int(p.blackout_shape_id),
            w["step_blocked"],
        ])
        world._launch(apply_source_snapshot_policy_v330,(world.envs,n.radio_n,n.radio_n),[
            n.state, w["rf_positions"], world._v330_scratch_gain,
            world._v330_last_sample_us, world._v330_last_episode,
            world._v330_last_tx, world._v330_last_rx, w["step_blocked"],
        ])
        if p.neighbor82_v377:
            # Same predicted pose as PHY gain: no 1s stale blackout MAC gate.
            from zhang_xue.gpu.kernels.phy_v67 import update_radio_blackout_v396
            world._launch(update_radio_blackout_v396,(world.envs,n.radio_n),[
                w["rf_positions"],n.data["radio_alive"],world.blackout_wp,
                n.data["radio_in_blackout_v396"],n.radio_n,len(world.blackouts),
                int(world.blackout_r),int(n.grid_w),cell_size,int(world.bo_stride),
                int(p.blackout_shape_id),w["step_blocked"],
            ])
        if p.obs_schema_v2:
            world._launch(capture_predicted_hello_v330, (world.envs, n.radio_n), [
                n.state, w["rf_positions"], w["candidates"], w["step_blocked"],
            ])
        n.step(
            duration_us=1_000_000//n_slices, max_events=p.max_events,
            tx_power_w=p.tx_power_w, cca_threshold_w=world.cca_w,
            noise_w=p.noise_power_w, snr_threshold=world.snr_lin,
            check_host_guards=False, failed=w["step_blocked"],
            clear_accumulators=(slice_index == 0),
            event_budget_baseline=world._v330_events_start,
        )
        from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
        world._launch(reject_mac_overflow_v248,world.envs,[
            n.data['overflow'],w['step_blocked'],w['failed'],w['safety_reason']])


def refresh_committed_phy_v414(world):
    """Publish the final pose through the same per-link cache policy."""
    from zhang_xue.gpu.kernels.gcs_rf_v323 import build_rf_positions_unfailed_v399
    from zhang_xue.gpu.kernels.phy_v67 import (
        compute_channel_gain_v67_unfailed, update_radio_blackout_v396)
    from zhang_xue.gpu.kernels.phy_motion_v330 import apply_source_snapshot_policy_v330
    w,n,p=world.buffers,world.network,world.params
    cell_size=float(getattr(world,"cell_size_m",50.0))
    blocked=w['post_step_blocked']
    world._launch(build_rf_positions_unfailed_v399,(world.envs,n.radio_n),[
        w['positions'],w['rf_positions'],float(p.gcs_rf_antenna_height_m),blocked])
    world._launch(compute_channel_gain_v67_unfailed,(world.envs,n.radio_n),[
        w['rf_positions'],n.data['radio_alive'],world.build_wp,world.blackout_wp,
        world._v330_scratch_gain,n.radio_n,len(world.buildings),len(world.blackouts),
        world.blackout_r,int(n.grid_w),cell_size,world.obstacle_model_id,float(p.per_building_loss_db),
        int(world.b_stride),int(world.bo_stride),int(p.blackout_shape_id),blocked])
    world._launch(apply_source_snapshot_policy_v330,(world.envs,n.radio_n,n.radio_n),[
        n.state,w['rf_positions'],world._v330_scratch_gain,world._v330_last_sample_us,
        world._v330_last_episode,world._v330_last_tx,world._v330_last_rx,blocked])
    if p.neighbor82_v377:
        world._launch(update_radio_blackout_v396,(world.envs,n.radio_n),[
            w['rf_positions'],n.data['radio_alive'],world.blackout_wp,
            n.data['radio_in_blackout_v396'],n.radio_n,len(world.blackouts),
            int(world.blackout_r),int(n.grid_w),cell_size,int(world.bo_stride),int(p.blackout_shape_id),blocked])
    world._capture_hello_offers(blocked)
