"""DEPRECATED: V373 ACK RF power PA correction for actual on-air ACK-only time.

Original motion debits baseline 1W during all radio TX; HELLO/DATA have their
own compensating per-frame RF PA charges. The only remaining TX kinds in
V365/V372 network are direct hop ACK and queued E2E ACK. Their actual airtime
is tx_airtime - HELLO_airtime - DATA_airtime including across MAC windows.
ACK RF is fixed per world at 0.1 or 0.5 W and does not change mid-frame.
"""
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,wp,HAS_WARP

if HAS_WARP:
    @wp.kernel
    def apply_ack_extra_energy_v373(
        net:NetworkBuffersV67,
        battery:wp.array2d(dtype=wp.float32),
        compensation:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),
        ack_rf_w:float,
    ):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0):
            return
        if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
            compensation[e,u]=0.0
            if battery[e,u]<=0.0:
                battery[e,u]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
            return
        total=net.tx_airtime[e,u]
        hello=net.hello_tx_airtime_us[e,u]
        data=net.data_tx_airtime_us[e,u]
        ack_us=total-hello-data
        if total<0 or hello<0 or data<0 or ack_us<0:
            # A corrupt/unsupported packet layout must not credit fake energy.
            net.overflow[e]=wp.uint8(1)
            return
        delta=(ack_rf_w-0.1)*5.0e-6*float(ack_us)
        y=-delta-compensation[e,u]
        t=battery[e,u]+y
        compensation[e,u]=(t-battery[e,u])-y
        battery[e,u]=wp.max(0.0,t)
        if battery[e,u]<=0.0:
            compensation[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
