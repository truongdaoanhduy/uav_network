"""Opt-in V267 fixed-altitude nadir sensing with formula-derived footprint.

Legacy V79/V249 kernels retain fixed 50m ABI and stable keyed-RNG behavior.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _sense_visible_lane_v249

if HAS_WARP:
    @wp.kernel
    def _sense_visible_radius_v267(
        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
        truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
        ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
        unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
        b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, seed: int,
        pd: float, pf: float, eta: float, static_raw_count: int,
        cooldown_steps: int, fov_radius_m: float, counter_rng: int,
    ):
        e, u = wp.tid()
        _sense_visible_lane_v249(
            e, u, counter_rng, net, pos, truth, ep_step, ep_id, battery, unsafe_mask, failed,
            b, n_b, b_stride, seed, pd, pf, eta, static_raw_count, cooldown_steps, fov_radius_m,
        )
