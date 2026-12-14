"""Shared V79/V80 reward dispatch, including the V404 symmetric FP32 DS fast path.

This module eliminates duplicated V79/V80 reward kernel invocations.  The
asymmetric DS case continues to use the original double-precision kernel.
"""
from zhang_xue.gpu.kernels.mission_v79_kernels import _reward_v79

def launch_reward_v405(world):
    p=world.params
    n=world.network
    w=world.buffers
    use_fp32=bool(world.logmf==world.logme)
    if use_fp32:
        from zhang_xue.gpu.kernels.ds_fp32_reward_v404 import _reward_fp32_v404
    kernel=(_reward_fp32_v404 if use_fp32 else _reward_v79)
    use_cache=bool(use_fp32 and getattr(p,"c3_gates_cognition_v401",False) and
                   'gcs_ds_cache_v407' in w)
    if use_cache:
        from zhang_xue.gpu.gcs_ds_cache_v407 import prepare_gcs_ds_cache_v407
        world._launch(prepare_gcs_ds_cache_v407,(world.envs,400),[
            n.state,w['episode_step'],w['gcs_tp_active'],
            w['gcs_tp_active_pre_reward_v407'],w['gcs_ds_cache_v407'],
            float(world.logmf),float(p.ds_aoi_eta),int(p.static_raw_count),
            int(p.zhang_max_fusion_v364),w['step_blocked'],1])
        world._gcs_ds_cache_prepared_for_apply_v407=True
    elif getattr(p,"c3_gates_cognition_v401",False) and 'gcs_tp_active_pre_reward_v407' in w:
        from zhang_xue.gpu.gcs_ds_cache_v407 import snapshot_gcs_tp_v407
        world._launch(snapshot_gcs_tp_v407,(world.envs,400),[
            w['gcs_tp_active'],w['gcs_tp_active_pre_reward_v407'],w['step_blocked']])
        world._gcs_ds_cache_prepared_for_apply_v407=True
    world._launch(kernel, world.envs, [
        n.state, w["truth"], w["team_u_prev"], w["gcs_tp"], w["gcs_tp_active"], w["gcs_tp_drops"],
        w["gcs_fp"], w["gcs_fp_ever"],
        w["battery"], w["episode_step"], w["failed"], w["safety_reason"], w["intervention"], w["reward"],
        w["reward_components"], w["terminated"], w["truncated"], w["done"], w["termination_reason"],
        *([float(world.logmf)] if use_fp32 else [world.logmf,world.logme]),
        float(p.ds_aoi_eta), int(p.static_raw_count),
        float(p.confirm_th), float(p.ds_uncertainty_ceiling),
        float(p.r_tp), float(p.r_fp), float(p.fp_hold), (int(p.enable_fp_unlatch) | (int(p.enable_tp_unlatch)<<1)),
        float(p.safety_failure_penalty), float(p.w_aoi), float(p.w_loc_team),
        float(p.w_blocked_motion), float(p.lambda_b), float(p.continuous_aoi_penalty_w),
        float(p.t_ref_s), int(p.horizon), int(p.shared_coverage_reward),
        {"ds_ignorance": 0, "deng_entropy": 1, "first_visit": 2}[p.exploration_reward_mode], int(p.num_targets),
        int(p.zhang_max_fusion_v364),
        *([w['gcs_ds_cache_v407'] if use_cache else w['obs'],int(use_cache)]
          if use_fp32 else []),
    ])
    from zhang_xue.gpu.kernels.mission_v93_validation import finalize_rejected_v248
    world._launch(finalize_rejected_v248, world.envs, [
        w["safety_reason"], w["reward"], w["reward_components"],
        w["terminated"], w["truncated"], w["done"], w["termination_reason"],
        w["v215_disk_penalty"], w["intervention"], w["unsafe_mask"],
        float(p.safety_failure_penalty),
    ])
