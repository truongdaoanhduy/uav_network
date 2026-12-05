"""Retire UAVs before opening an energy-unfunded fixed-duration tick."""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

if HAS_WARP:
    @wp.kernel
    def retire_unfunded_v252(
        net: NetworkBuffersV67, battery: wp.array2d(dtype=wp.float32),
        compensation: wp.array2d(dtype=wp.float32), blocked: wp.array(dtype=wp.uint8),
        reserve_j: float,
    ):
        # One thread per world to avoid duplicate gain writes from two retirements.
        e = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for u in range(6):
            if battery[e,u] > 0.0 and battery[e,u] < reserve_j:
                battery[e,u] = 0.0
                compensation[e,u] = 0.0
                net.radio_alive[e,u] = wp.uint8(0)
                for r in range(7):
                    net.gain[e,u,r] = 0.0
                    net.gain[e,r,u] = 0.0
