"""Debit nonnegative actual radio energy once, before propulsion.

Mode-2 source ACK sidecars may overlap a main TX, as in pinned UavNetSim.
Their airtime is additive; this kernel does not impose a new duplex model.
"""
from zhang_xue.gpu.state_v67 import wp, NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383

@wp.kernel
def debit_actual_radio_v383(net:NetworkBuffersV67,dims:SimDimsV67,
    battery:wp.array2d(dtype=wp.float32),comp:wp.array2d(dtype=wp.float32),
    blocked:wp.array(dtype=wp.uint8),actual:wp.array2d(dtype=wp.float32),
    dt_s:float,pa_dc_w:float,idle_w:float,rx_w:float):
    e,u=wp.tid()
    actual[e,u]=0.0
    net.radio_listen_energy_j[e,u]=0.0
    if blocked[e]!=wp.uint8(0):
        return
    if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
        comp[e,u]=0.0
        if battery[e,u]<=0.0:
            battery[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
        return
    total_us=net.tx_airtime[e,u]
    hello_us=net.hello_tx_airtime_us[e,u]
    data_us=net.data_tx_airtime_us[e,u]
    ack_us=total_us-hello_us-data_us
    if total_us<0 or hello_us<0 or data_us<0 or ack_us<0:
        net.overflow[e]=wp.uint8(1)
        return
    joules=pa_dc_w*float(total_us)*1.e-6
    if dims.hello_power_control!=0:
        joules+=net.hello_extra_energy_j[e,u]
    if dims.data_power_control!=0:
        joules+=net.data_extra_energy_j[e,u]
    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
    listen_j=0.0
    if dims.radio_listen_energy!=0:
        # PA spend is additive; receiver unavailability is an interval union.
        busy_us=net.tx_union_airtime_us_v388[e,u] if dims.route_mode==2 else total_us
        if busy_us<0 or float(busy_us)>dt_s*1.e6+1.0:
            net.overflow[e]=wp.uint8(1)
            return
        listen_s=wp.max(0.0,dt_s-float(busy_us)*1.e-6)
        # In mode-2 this is union-merged CCA-busy RX exposure, not merely
        # successful PHY decode time. Keep key for checkpoint ABI.
        decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
        joules+=listen_j
    if joules<0.0:
        net.overflow[e]=wp.uint8(1)
        return
    actual[e,u]=wp.min(battery[e,u],joules)
    # Diagnostic listen energy is *funded* battery spend, not an unfunded
    # request when a radio exhausts its last joules in this MAC window.
    if dims.radio_listen_energy!=0:
        funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
        net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
    y=-joules-comp[e,u]
    value=battery[e,u]+y
    comp[e,u]=(value-battery[e,u])-y
    battery[e,u]=wp.max(0.0,value)
    if battery[e,u]<=0.0:
        comp[e,u]=0.0
        net.radio_alive[e,u]=wp.uint8(0)
