"""Unchanged optional disk-penalty helpers extracted from V80."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
from .mission_v79_kernels import N_UAV

if HAS_WARP:
    @wp.func
    def _apply_disk_penalty_v215(e: int,
        act: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        reward: wp.array(dtype=wp.float32),
        comps: wp.array2d(dtype=wp.float32),
        per_env_penalty: wp.array(dtype=wp.float32),
        weight: float, squared: int,
    ):
        penalty=float(0.0)
        for i in range(N_UAV):
            if battery[e,i]<=0.0:
                continue
            ax=wp.clamp(act[e,i,0],-1.0,1.0)
            ay=wp.clamp(act[e,i,1],-1.0,1.0)
            excess=wp.max(0.0,wp.sqrt(ax*ax+ay*ay)-1.0)
            if squared!=0:
                penalty=penalty+weight*excess*excess
            else:
                penalty=penalty+weight*excess
        per_env_penalty[e]=penalty
        reward[e]=reward[e]-penalty
        # Existing V79 comps index 5 is the SAFETY-PENALTY channel.
        # In V215 experiment only this value is TOTAL (shield + disk residual).
        # Keep sum(components)==reward invariant; separate actual disk term
        # in per_env_penalty for reporting. Do not label #5 shield-only.
        comps[e,5]=comps[e,5]-penalty

    @wp.kernel
    def _v215_post_reward_disk_excess(
        act: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        reward: wp.array(dtype=wp.float32),
        comps: wp.array2d(dtype=wp.float32),
        per_env_penalty: wp.array(dtype=wp.float32),
        weight: float, squared: int, safety_reason: wp.array(dtype=wp.uint8),
    ):
        e=wp.tid()
        if (safety_reason[e] & wp.uint8(16)) != wp.uint8(0):
            per_env_penalty[e] = 0.0
            return
        _apply_disk_penalty_v215(e, act, battery, reward, comps, per_env_penalty, weight, squared)

    @wp.kernel
    def _v215_post_reward_disk_excess_open(
        act: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        reward: wp.array(dtype=wp.float32),
        comps: wp.array2d(dtype=wp.float32),
        per_env_penalty: wp.array(dtype=wp.float32),
        weight: float, squared: int,
        blocked: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        if blocked[e] != wp.uint8(0):
            per_env_penalty[e]=0.0
            return
        _apply_disk_penalty_v215(e, act, battery, reward, comps, per_env_penalty, weight, squared)

