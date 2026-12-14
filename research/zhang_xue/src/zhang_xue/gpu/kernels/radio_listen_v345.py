"""DEPRECATED: V345 opt-in RX-decode and IDLE/CCA radio listening energy estimator.

Radio is assumed awake between transmissions. TX baseline DC cost is already
charged separately. Mode-2 RX time is the union of RF-busy intervals above CCA (including failed
frames and overhearing), clipped against TX time. Legacy mode keeps decoded-RX
accounting. The historical array key is rx_decoded_airtime_us for checkpoint
ABI compatibility; its mode-2 semantics changed in V384. PA/idle power is a user
hardware profile, never a fictional universal Wi-Fi constant. No sleep model.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,NetworkBuffersV67,wp
if HAS_WARP:
    from .battery_debit_v388 import debit_battery_v388
    @wp.func
    def _lane_apply_radio_listen_energy_v345(e:int,u:int,net:NetworkBuffersV67,
        battery:wp.array2d(dtype=wp.float32),
        compensation:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),
        dt_s:float,idle_w:float,rx_w:float):
        if blocked[e]!=wp.uint8(0):return
        net.radio_listen_energy_j[e,u]=0.0
        if battery[e,u]<=0.0:
            compensation[e,u]=0.0
            battery[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
            return
        if net.radio_alive[e,u]==wp.uint8(0):return
        # Retain original ABI; the old kernel has no SimDimsV67 routing flag.
        # Prefer actual union when reported; otherwise preserve legacy TX.
        union_us=net.tx_union_airtime_us_v388[e,u]
        tx_us=union_us if union_us>0 else net.tx_airtime[e,u]
        if tx_us<0 or float(tx_us)>dt_s*1.e6+1.0:
            net.overflow[e]=wp.uint8(1)
            return
        tx_s=wp.min(dt_s,wp.max(0.0,float(tx_us)*1.e-6))
        listen_s=wp.max(0.0,dt_s-tx_s)
        decoded_rx_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        # P_IDLE is the baseline for listening, including active carrier sensing.
        # Busy PHY listening costs (P_RX-P_IDLE), including failed decodes in mode-2.
        joules=idle_w*listen_s+(rx_w-idle_w)*decoded_rx_s
        net.radio_listen_energy_j[e,u]=wp.min(wp.max(0.0,battery[e,u]-compensation[e,u]),joules)
        debit_battery_v388(battery,compensation,e,u,joules)
        if battery[e,u]<=0.0:
            net.radio_alive[e,u]=wp.uint8(0)


    @wp.kernel
    def apply_radio_listen_energy_v345(net:NetworkBuffersV67,
        battery:wp.array2d(dtype=wp.float32),
        compensation:wp.array2d(dtype=wp.float32),
        blocked:wp.array(dtype=wp.uint8),
        dt_s:float,idle_w:float,rx_w:float):
        e,u=wp.tid()
        if u!=0:return
        if blocked[e]!=wp.uint8(0) or net.overflow[e]!=wp.uint8(0):return
        # Validate the entire world before changing any UAV's balance.
        for j in range(battery.shape[1]):
            if net.radio_alive[e,j]==wp.uint8(0) or battery[e,j]<=0.0:continue
            union_us=net.tx_union_airtime_us_v388[e,j]
            tx_us=union_us if union_us>0 else net.tx_airtime[e,j]
            if (tx_us<0 or float(tx_us)>dt_s*1.e6+1.0 or
                    not wp.isfinite(dt_s) or dt_s<=0.0 or
                    not wp.isfinite(idle_w) or not wp.isfinite(rx_w) or
                    idle_w<0.0 or rx_w<idle_w):
                net.overflow[e]=wp.uint8(1)
                return
        for j in range(battery.shape[1]):
            _lane_apply_radio_listen_energy_v345(e,j,net,battery,compensation,blocked,dt_s,idle_w,rx_w)
