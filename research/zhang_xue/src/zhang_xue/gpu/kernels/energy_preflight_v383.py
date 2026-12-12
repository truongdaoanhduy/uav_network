"""Retirement eligibility is decided from the pre-MAC battery, once per tick."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.kernel
    def snapshot_preflight_v383(battery:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),reserve_j:float,
        retire:wp.array2d(dtype=wp.uint8),writeoff:wp.array2d(dtype=wp.float32)):
        e,u=wp.tid()
        writeoff[e,u]=0.0
        retire[e,u]=wp.uint8(0)
        if blocked[e]==wp.uint8(0) and battery[e,u]>0.0 and battery[e,u]<reserve_j:
            retire[e,u]=wp.uint8(1)

    @wp.kernel
    def commit_retirement_v383(battery:wp.array2d(dtype=wp.float32),
        compensation:wp.array2d(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        retire:wp.array2d(dtype=wp.uint8),writeoff:wp.array2d(dtype=wp.float32)):
        e,u=wp.tid()
        if blocked[e]==wp.uint8(0) and retire[e,u]!=wp.uint8(0):
            writeoff[e,u]=wp.max(0.0,battery[e,u]-compensation[e,u])
            battery[e,u]=0.0
            compensation[e,u]=0.0
