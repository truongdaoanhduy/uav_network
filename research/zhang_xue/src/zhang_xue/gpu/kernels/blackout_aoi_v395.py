"""Xue 2026 per-UAV blackout dwell and optional normalized penalty."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
from .phy_v67 import _in_blackout_v67

if HAS_WARP:
    @wp.kernel
    def update_blackout_aoi_timed_v413(
        pos:wp.array3d(dtype=wp.float32),
        theta:wp.array2d(dtype=wp.int32),
        norm:wp.array2d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        blackouts:wp.array2d(dtype=wp.int32),
        n_bo:int,rad:int,bo_stride:int,shape:int,
        blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
        theta_f:float,dt_s:float,
    ):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        if battery[e,u]<=0.0:
            theta[e,u]=0
            norm[e,u]=0.0
            return
        inside=_in_blackout_v67(pos[e,u,0],pos[e,u,1],20,50.0,
            blackouts,n_bo,rad,e*bo_stride,bo_stride,shape)
        steps=theta[e,u]+1 if inside!=0 else 0
        theta[e,u]=steps
        norm[e,u]=wp.min(1.0,float(steps)*dt_s/wp.max(1.0e-6,theta_f))


    # V413: 12-argument V395 compatibility keeps the historical dt=1s semantics.
    @wp.kernel
    def update_blackout_aoi_v395(
        pos:wp.array3d(dtype=wp.float32),
        theta:wp.array2d(dtype=wp.int32),
        norm:wp.array2d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        blackouts:wp.array2d(dtype=wp.int32),
        n_bo:int,rad:int,bo_stride:int,shape:int,
        blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
        theta_f:float,
    ):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        if battery[e,u]<=0.0:
            theta[e,u]=0
            norm[e,u]=0.0
            return
        inside=_in_blackout_v67(pos[e,u,0],pos[e,u,1],20,50.0,
            blackouts,n_bo,rad,e*bo_stride,bo_stride,shape)
        steps=theta[e,u]+1 if inside!=0 else 0
        theta[e,u]=steps
        norm[e,u]=wp.min(1.0,float(steps)/wp.max(1.0e-6,theta_f))

    @wp.kernel
    def reset_blackout_aoi_v395(
        done:wp.array(dtype=wp.uint8),theta:wp.array2d(dtype=wp.int32),
        norm:wp.array2d(dtype=wp.float32),
    ):
        e,u=wp.tid()
        if done[e]!=wp.uint8(0):
            theta[e,u]=0
            norm[e,u]=0.0

    @wp.kernel
    def apply_blackout_penalty_v395(
        norm:wp.array2d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        reward:wp.array(dtype=wp.float32),
        components:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),weight:float,
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0) or weight<=0.0:
            return
        total=float(0.0)
        for u in range(norm.shape[1]):
            if battery[e,u]>0.0:
                total+=norm[e,u]
        # Xue Eq.(15): fleet-average freshness; K remains six even if UAVs retire.
        p=weight*(total/6.0)
        reward[e]-=p
        components[e,7]-=p

    @wp.kernel
    def snapshot_v79_step_blocked_v401(done:wp.array(dtype=wp.uint8),
        failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        blocked[e]=done[e] | failed[e]
