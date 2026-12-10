"""ACK power: zero means inherit the current legacy TX setting."""
from zhang_xue.gpu.state_v67 import SimDimsV67, wp

@wp.func
def ack_tx_w_v383(dims: SimDimsV67, base_w: float) -> float:
    return dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_w
