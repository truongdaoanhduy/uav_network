"""Mute unfunded UAVs before MAC; retire them only on a complete window."""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

if HAS_WARP:
    @wp.kernel
    def mute_unfunded_v252(
        net: NetworkBuffersV67, battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        reserve_j: float,
    ):
        # One thread per world to avoid duplicate gain writes from two retirements.
        e = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for u in range(6):
            if battery[e,u] > 0.0 and battery[e,u] < reserve_j:
                net.radio_alive[e,u] = wp.uint8(0)
                for r in range(7):
                    net.gain[e,u,r] = 0.0
                    net.gain[e,r,u] = 0.0

    def commit_retirement_v252(*args,**kwargs):
        raise RuntimeError('Legacy post-MAC retirement is unsafe; use snapshot_preflight_v383 + commit_retirement_v383 instead')

    @wp.kernel
    def mute_unfunded_v400(net:NetworkBuffersV67,
        retire:wp.array2d(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8)):
        """V400: mute from exact preflight mask instead of recomputing threshold."""
        e=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        for u in range(6):
            if retire[e,u]!=wp.uint8(0):
                net.radio_alive[e,u]=wp.uint8(0)
                for rr in range(7):
                    net.gain[e,u,rr]=0.0
                    net.gain[e,rr,u]=0.0
