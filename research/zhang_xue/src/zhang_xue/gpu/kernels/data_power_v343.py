"""DEPRECATED: V343 actual frame-power DATA energy correction to 100 mW radio baseline.

Pairs with events_v67 cross-window DATA airtime accounting. PHY power was
captured at frame TX start (never changed mid-frame), excludes HELLO/ACK.
No RX/IDLE energy calibration here.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,NetworkBuffersV67,wp

if HAS_WARP:
    @wp.kernel
    def apply_data_extra_energy_v343(net:NetworkBuffersV67,
                                     battery:wp.array2d(dtype=wp.float32),
                                     compensation:wp.array2d(dtype=wp.float32),
                                     blocked:wp.array(dtype=wp.uint8)):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
            compensation[e,u]=0.0
            if battery[e,u]<=0.0:
                battery[e,u]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
            return
        delta=net.data_extra_energy_j[e,u]
        y=-delta-compensation[e,u]
        t=battery[e,u]+y
        compensation[e,u]=(t-battery[e,u])-y
        battery[e,u]=wp.max(0.0,t)
        if battery[e,u]<=0.0:
            compensation[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
