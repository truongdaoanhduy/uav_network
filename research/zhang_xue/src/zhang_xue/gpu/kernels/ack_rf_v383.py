"""ACK power: zero means inherit the current legacy TX setting."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    from zhang_xue.gpu.state_v67 import SimDimsV67, NetworkBuffersV67
    @wp.func
    def ack_tx_w_v383(dims: SimDimsV67, base_w: float) -> float:
        return dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_w


    @wp.func
    def ack_tx_w_v392(s: NetworkBuffersV67, dims: SimDimsV67, e: int, sender: int, base_w: float) -> float:
        """V392 only: ACK uses physical transmitter's action (not DATA source's)."""
        if dims.ack_power_control_v392 != 0:
            return s.ack_power_setting_v392[e,sender]
        return ack_tx_w_v383(dims,base_w)

    @wp.func
    def ack_sidecar_w_v392(s: NetworkBuffersV67, dims: SimDimsV67, e: int, sender: int, slot: int, base_w: float) -> float:
        """Source sidecar ACK keeps launch power even if next Actor action changes."""
        if dims.ack_power_control_v392 != 0:
            return s.direct_ack_power_v392[e,sender+slot*dims.n_radio]
        return ack_tx_w_v383(dims,base_w)
