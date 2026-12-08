"""V345 opt-in RX-decode and IDLE/CCA radio listening energy estimator.

Radio is assumed awake between transmissions. TX baseline DC cost is already
charged separately. RX time counts only successfully decoded PHY frames: failed
RX/interference/busy preambles are assigned to IDLE rather than RX; therefore
for P_RX>=P_IDLE this underestimates total RX energy. PA/idle power is a user
hardware profile, never a fictional universal Wi-Fi constant. No sleep model.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,NetworkBuffersV67,wp
if HAS_WARP:
    @wp.kernel
    def apply_radio_listen_energy_v345(net:NetworkBuffersV67,
        battery:wp.array2d(dtype=wp.float32),
        compensation:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),
        dt_s:float,idle_w:float,rx_w:float):
        e,u=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        net.radio_listen_energy_j[e,u]=0.0
        if net.radio_alive[e,u]==wp.uint8(0):return
        tx_s=wp.min(dt_s,wp.max(0.0,float(net.tx_airtime[e,u])*1.e-6))
        listen_s=wp.max(0.0,dt_s-tx_s)
        decoded_rx_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        # P_IDLE is the baseline for listening, including active carrier sensing.
        # Successfully decoded frames cost additional (P_RX-P_IDLE).
        joules=idle_w*listen_s+(rx_w-idle_w)*decoded_rx_s
        net.radio_listen_energy_j[e,u]=joules
        y=-joules-compensation[e,u]
        value=battery[e,u]+y
        compensation[e,u]=(value-battery[e,u])-y
        battery[e,u]=wp.max(0.0,value)
        if battery[e,u]<=0.0:
            net.radio_alive[e,u]=wp.uint8(0)
