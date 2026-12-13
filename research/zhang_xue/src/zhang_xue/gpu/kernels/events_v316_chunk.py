"""V316 experimental: bounded-environment CUDA launch with identical per-world state machine.

This delegates to the original V316 _step_v67_lane; only per-kernel grid size
is bounded to reduce compiler local-memory pressure on a 12GB GPU.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, SimDimsV67, wp
if HAS_WARP:
    wp.set_module_options({"enable_backward": False})
    from zhang_xue.gpu.kernels.events_v67 import _step_v67_lane
    from zhang_xue.gpu.kernels.event_phases_v395 import _clear_step_accumulators_v395

    @wp.kernel
    def step_v316_masked_chunk(
        s: NetworkBuffersV67, dims: SimDimsV67,
        active_mask: wp.array(dtype=wp.uint8),
        dur_us: int, max_ev: int,
        tx_p: float, cca_th: float, noise_w: float, snr_th: float,
        world_offset: int,
        clear_accumulators:int,
        event_budget_start:wp.array(dtype=wp.int32),
    ):
        e = wp.tid() + world_offset
        if active_mask[e] == wp.uint8(0):
            return
        if clear_accumulators!=0:
            _clear_step_accumulators_v395(s.ack_extra_energy_j_v392,s.data_extra_energy_j,s.data_tx_airtime_us,s.hello_extra_energy_j,s.hello_tx_airtime_us,s.radio_listen_energy_j,s.rx_decoded_airtime_us,s.tx_airtime,s.tx_union_airtime_us_v388,dims,e)
        used=s.event_count[e]-event_budget_start[e]
        if used<0 or used>max_ev:
            s.overflow[e]=wp.uint8(1)
            return
        _step_v67_lane(e,s,dims,dur_us,max_ev-used,tx_p,cca_th,noise_w,snr_th)
