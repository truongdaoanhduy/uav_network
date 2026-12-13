"""Frame RF snapshot shared by carrier sensing and source PHY."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, SimDimsV67, ST_TX_ACK

if HAS_WARP:
    @wp.func
    def _v337_main_tx_w(frame_power: wp.array2d(dtype=wp.float32),
                        radio_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67,
                        e: int, tx: int, base_w: float) -> float:
        # A source route (mode 2) always snapshots active HELLO/DATA/ACK
        # power at TX start, even when only DATA power is controlled or
        # ACK uses a fixed value different from the baseline.  Preserve
        # legacy no-power-control fallback for mode-0/1 experiments.
        return (frame_power[e, tx]
                if (dims.route_mode == 2 or int(radio_state[e,tx]) == ST_TX_ACK or dims.hello_power_control != 0
                    or dims.data_power_control != 0) else base_w)

