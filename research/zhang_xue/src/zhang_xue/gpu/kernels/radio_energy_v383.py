"""Two-phase, per-environment atomic radio debit (D5-15).

Validate all six UAV requests, reject any overflow, THEN mutate batteries.
There is intentionally no single-phase per-UAV debit entrypoint: a sibling
can discover invalid MAC state on CUDA after another thread has committed.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, SOURCE_PHY_ACK_CAP

if HAS_WARP:
    from zhang_xue.gpu.state_v67 import wp, NetworkBuffersV67, SimDimsV67
    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383

    @wp.func
    def _lane_validate_radio_energy_v383(e:int,u:int,net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        requested: wp.array2d(dtype=wp.float32),
        requested_listen: wp.array2d(dtype=wp.float32),
        dt_s: float, pa_dc_w: float, idle_w: float, rx_w: float):
        requested[e,u]=0.0
        requested_listen[e,u]=0.0
        if blocked[e]!=wp.uint8(0) or net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
            return
        total_us=net.tx_airtime[e,u]
        hu=net.hello_tx_airtime_us[e,u]
        du=net.data_tx_airtime_us[e,u]
        ack_us=total_us-hu-du
        if total_us<0 or hu<0 or du<0 or ack_us<0:
            net.overflow[e]=wp.uint8(1)
            return
        # D5-17: one step cannot fund more ACK than all bounded streams
        # could physically transmit in that time. Include microsecond roundoff.
        if dims.route_mode==2 and float(ack_us)>float(SOURCE_PHY_ACK_CAP)*dt_s*1.e6+float(SOURCE_PHY_ACK_CAP):
            net.overflow[e]=wp.uint8(1)
            return
        if dims.route_mode==2:
            busy_union=net.tx_union_airtime_us_v388[e,u]
            if (busy_union<0 or busy_union>total_us or
                    (total_us>0 and busy_union==0) or float(busy_union)>dt_s*1.e6+1.0):
                net.overflow[e]=wp.uint8(1)
                return

        joules=pa_dc_w*float(total_us)*1.e-6
        # D2-03: one physical PA has one static bias, even if main TX and
        # sidecar ACK intervals overlap. Dynamic power extras are per-stream.
        if dims.route_mode==2:
            busy_union=net.tx_union_airtime_us_v388[e,u]
            if busy_union>0 and busy_union<total_us:
                pa_static=wp.max(0.0,pa_dc_w-dims.pa_slope*net.tx_power_current[e])
                joules-=pa_static*float(total_us-busy_union)*1.e-6
        if dims.hello_power_control!=0:
            joules+=net.hello_extra_energy_j[e,u]
        if dims.data_power_control!=0:
            joules+=net.data_extra_energy_j[e,u]
        if dims.ack_power_control_v392!=0:
            joules+=net.ack_extra_energy_j_v392[e,u]
        else:
            joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*(dims.pa_slope*1.e-6)*float(ack_us)
        listen=0.0
        if dims.radio_listen_energy!=0:
            busy_us=net.tx_union_airtime_us_v388[e,u] if dims.route_mode==2 else total_us
            if busy_us<0 or float(busy_us)>dt_s*1.e6+1.0:
                net.overflow[e]=wp.uint8(1)
                return
            listen_s=wp.max(0.0,dt_s-float(busy_us)*1.e-6)
            decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
            listen=idle_w*listen_s+(rx_w-idle_w)*decoded_s
            joules+=listen
        if not wp.isfinite(joules) or joules < -1.e-6 or not wp.isfinite(listen):
            net.overflow[e]=wp.uint8(1)
            return
        requested[e,u]=wp.max(0.0,joules)
        requested_listen[e,u]=listen


    @wp.kernel
    def validate_radio_energy_v383(net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        requested: wp.array2d(dtype=wp.float32),
        requested_listen: wp.array2d(dtype=wp.float32),
        dt_s: float, pa_dc_w: float, idle_w: float, rx_w: float):
        e,u=wp.tid()
        if u!=0:return
        for j in range(requested.shape[1]):
            _lane_validate_radio_energy_v383(e,j,net,dims,battery,blocked,requested,requested_listen,dt_s,pa_dc_w,idle_w,rx_w)

    @wp.kernel
    def commit_actual_radio_v383(net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32), comp: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8), actual: wp.array2d(dtype=wp.float32),
        requested: wp.array2d(dtype=wp.float32),
        requested_listen: wp.array2d(dtype=wp.float32)):
        e,u=wp.tid()
        actual[e,u]=0.0
        net.radio_listen_energy_j[e,u]=0.0
        if blocked[e]!=wp.uint8(0) or net.overflow[e]!=wp.uint8(0):
            return
        if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
            if battery[e,u]<=0.0:
                comp[e,u]=0.0
                battery[e,u]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
            return
        joules=requested[e,u]
        available=wp.max(0.0,battery[e,u]-comp[e,u])
        funded=wp.min(available,joules)
        actual[e,u]=funded
        if dims.radio_listen_energy!=0:
            fraction=wp.clamp(funded/joules,0.0,1.0) if joules>0.0 else 0.0
            net.radio_listen_energy_j[e,u]=requested_listen[e,u]*fraction
        y=-joules-comp[e,u]
        value=battery[e,u]+y
        if value<=0.0:
            battery[e,u]=0.0
            comp[e,u]=0.0
            net.radio_alive[e,u]=wp.uint8(0)
        else:
            comp[e,u]=(value-battery[e,u])-y
            battery[e,u]=value

    @wp.func
    def _zero_radio_scratch_v406(
        net:NetworkBuffersV67,actual:wp.array2d(dtype=wp.float32),e:int,
    ):
        for j in range(actual.shape[1]):
            actual[e,j]=0.0
            net.radio_listen_energy_j[e,j]=0.0

    @wp.kernel
    def debit_actual_radio_v383(net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32), comp: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8), actual: wp.array2d(dtype=wp.float32),
        dt_s: float, pa_dc_w: float, idle_w: float, rx_w: float):
        """Compatibility ABI: serial per-world atomic validation then debit.

        Historical tests launch this with (envs,n_uav). Only thread u=0
        mutates a world; no per-UAV sibling race or partially charged battery.
        High-throughput mission uses validate→reject→commit instead.
        """
        e,u=wp.tid()
        if u!=0:
            return
        _zero_radio_scratch_v406(net,actual,e)
        if blocked[e]!=wp.uint8(0) or net.overflow[e]!=wp.uint8(0):
            return
        # First pass: examine ALL radios before changing a single battery.
        for j in range(actual.shape[1]):
            actual[e,j]=0.0
            net.radio_listen_energy_j[e,j]=0.0
            if net.radio_alive[e,j]==wp.uint8(0) or battery[e,j]<=0.0:
                continue
            total_us=net.tx_airtime[e,j]
            hu=net.hello_tx_airtime_us[e,j]
            du=net.data_tx_airtime_us[e,j]
            ack_us=total_us-hu-du
            if total_us<0 or hu<0 or du<0 or ack_us<0:
                net.overflow[e]=wp.uint8(1)
                _zero_radio_scratch_v406(net,actual,e)
                return
            if dims.route_mode==2 and float(ack_us)>float(SOURCE_PHY_ACK_CAP)*dt_s*1.e6+float(SOURCE_PHY_ACK_CAP):
                net.overflow[e]=wp.uint8(1)
                _zero_radio_scratch_v406(net,actual,e)
                return
            if dims.route_mode==2:
                busy_union=net.tx_union_airtime_us_v388[e,j]
                if (busy_union<0 or busy_union>total_us or
                        (total_us>0 and busy_union==0) or float(busy_union)>dt_s*1.e6+1.0):
                    net.overflow[e]=wp.uint8(1)
                    _zero_radio_scratch_v406(net,actual,e)
                    return
            joules=pa_dc_w*float(total_us)*1.e-6
            if dims.route_mode==2:
                busy_union=net.tx_union_airtime_us_v388[e,j]
                if busy_union>0 and busy_union<total_us:
                    pa_static=wp.max(0.0,pa_dc_w-dims.pa_slope*net.tx_power_current[e])
                    joules-=pa_static*float(total_us-busy_union)*1.e-6
            if dims.hello_power_control!=0:
                joules+=net.hello_extra_energy_j[e,j]
            if dims.data_power_control!=0:
                joules+=net.data_extra_energy_j[e,j]
            if dims.ack_power_control_v392!=0:
                joules+=net.ack_extra_energy_j_v392[e,j]
            else:
                joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*(dims.pa_slope*1.e-6)*float(ack_us)
            listen=0.0
            if dims.radio_listen_energy!=0:
                busy_us=net.tx_union_airtime_us_v388[e,j] if dims.route_mode==2 else total_us
                if busy_us<0 or float(busy_us)>dt_s*1.e6+1.0:
                    net.overflow[e]=wp.uint8(1)
                    _zero_radio_scratch_v406(net,actual,e)
                    return
                listen_s=wp.max(0.0,dt_s-float(busy_us)*1.e-6)
                decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,j])*1.e-6))
                listen=idle_w*listen_s+(rx_w-idle_w)*decoded_s
                joules+=listen
            if not wp.isfinite(joules) or not wp.isfinite(listen) or joules < -1.e-6:
                net.overflow[e]=wp.uint8(1)
                _zero_radio_scratch_v406(net,actual,e)
                return
            # Scratch only. No battery or radio-alive mutation until valid.
            actual[e,j]=wp.max(0.0,joules)
            net.radio_listen_energy_j[e,j]=listen
        for j in range(actual.shape[1]):
            if net.radio_alive[e,j]==wp.uint8(0) or battery[e,j]<=0.0:
                if battery[e,j]<=0.0:
                    comp[e,j]=0.0
                    battery[e,j]=0.0
                    net.radio_alive[e,j]=wp.uint8(0)
                actual[e,j]=0.0
                net.radio_listen_energy_j[e,j]=0.0
                continue
            joules=actual[e,j]
            available=wp.max(0.0,battery[e,j]-comp[e,j])
            paid=wp.min(available,joules)
            actual[e,j]=paid
            if dims.radio_listen_energy!=0:
                fraction=wp.clamp(paid/joules,0.0,1.0) if joules>0.0 else 0.0
                net.radio_listen_energy_j[e,j]=net.radio_listen_energy_j[e,j]*fraction
            y=-joules-comp[e,j]
            value=battery[e,j]+y
            if value<=0.0:
                battery[e,j]=0.0
                comp[e,j]=0.0
                net.radio_alive[e,j]=wp.uint8(0)
            else:
                comp[e,j]=(value-battery[e,j])-y
                battery[e,j]=value
