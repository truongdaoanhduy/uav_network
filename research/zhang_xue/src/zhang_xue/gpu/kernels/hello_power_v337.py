"""DEPRECATED: V337 source-independent per-radio HELLO power and exact extra-PA joules.

Source DATA, MAC ACK and network-layer ACK keep 0.1 W; only active HELLO
uses sampled power. The base mission charges 0.5 + 0.1/0.2 W for all TX
slots, so the correction is (P_HELLO - 0.1)/0.2 * measured HELLO airtime.
Do not scale channel gain: power is applied to PHY desired/interference/CCA.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

if HAS_WARP:
    @wp.kernel
    def apply_hello_extra_energy_v337(
        net: NetworkBuffersV67,
        battery: wp.array2d(dtype=wp.float32),
        battery_comp: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e,u=wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
            battery_comp[e,u]=0.0
            if battery[e,u]<=0.0:
                battery[e,u]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
            return
        # This may be negative (lower HELLO Ptx than 100mW); it is the exact
        # correction to the base charge, not an extra discount/reward.
        delta=net.hello_extra_energy_j[e,u]
        y=-delta-battery_comp[e,u]
        t=battery[e,u]+y
        battery_comp[e,u]=(t-battery[e,u])-y
        battery[e,u]=wp.max(0.0,t)
        if battery[e,u]<=0.0:
            battery_comp[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
