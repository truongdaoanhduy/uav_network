"""Source PHY: decode-time desired power, integrated interference, sticky blackout."""
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
    from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
    from zhang_xue.gpu.state_v67 import (HAS_WARP,wp,NetworkBuffersV67,SimDimsV67,
        SOURCE_PHY_ACK_CAP,NEVER_US,ST_TX,ST_TX_ACK,UAVNETSIM_CCA_W)
    from .frame_rf_v383 import _v337_main_tx_w
    from .ack_rf_v383 import ack_sidecar_w_v392
    from .mac_storage_v383 import _channel_overlaps_v323,_selected_cca_channel_v384

    @wp.func
    def _accumulate_frame_rx_v394(nb_direct_ack_end: wp.array2d(dtype=wp.int32),nb_direct_ack_power_v392: wp.array2d(dtype=wp.float32),nb_dsdv_purge_due: wp.array2d(dtype=wp.int32),nb_frame_tx_power: wp.array2d(dtype=wp.float32),nb_gain: wp.array3d(dtype=wp.float32),nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_rx_interf_energy: wp.array2d(dtype=wp.float32),nb_rx_rf_exposure_v383: wp.array2d(dtype=wp.float32),nb_state: wp.array2d(dtype=wp.int8),dims:SimDimsV67,e:int,
            target:int,kind:int,ch:int,desired_w:float,rx:int,frame:int,
            frame_dt:float,tx_p:float,ack_cap:int):
        n=dims.n_radio
        idx=n+frame*n+rx
        if nb_radio_alive[e,rx]==wp.uint8(0):
            nb_rx_rf_exposure_v383[e,idx]=-1.0
            return
        gain=nb_gain[e,target,rx]
        if gain<=0.0:
            # Signal cannot survive a blackout occurring at any time in frame.
            nb_rx_rf_exposure_v383[e,idx]=-1.0
        elif nb_rx_rf_exposure_v383[e,idx]>=0.0:
            nb_rx_rf_exposure_v383[e,idx]+=desired_w*gain*frame_dt
        interference=float(0.0)
        for other in range(n):
            if nb_radio_alive[e,other]==wp.uint8(0):continue
            g_int=1.0 if other==rx else nb_gain[e,other,rx]
            if g_int<=0.0:continue
            st=int(nb_state[e,other])
            if (st==ST_TX or st==ST_TX_ACK) and not (other==target and kind==0):
                och=int(nb_dsdv_purge_due[e,other+2*n])
                if _channel_overlaps_v323(dims.source_multichannel,ch,och)!=0:
                    interference+=_v337_main_tx_w(nb_frame_tx_power,nb_state,dims,e,other,tx_p)*g_int
            for k in range(ack_cap):
                if nb_direct_ack_end[e,other+k*n]!=NEVER_US and not (other==target and kind==1+k):
                    och=int(nb_dsdv_purge_due[e,other+(3 if k==0 else 4+k)*n])
                    if _channel_overlaps_v323(dims.source_multichannel,ch,och)!=0:
                        interference+=ack_sidecar_w_v392(nb_direct_ack_power_v392,dims,e,other,k,tx_p)*g_int
        nb_rx_interf_energy[e,idx]+=interference*frame_dt

    @wp.func
    def _source_overlap_energy_v384(nv_0: NV411_source_overlap_energy_v384_0,nv_1: NV411_source_overlap_energy_v384_1,nv_2: NV411_source_overlap_energy_v384_2,dims:SimDimsV67,e:int,
                                    until_us:int,tx_p:float,cca_th:float,decode_th:float=0.0):
        dt=until_us-nv_1.rx_interf_last_us[e,0]
        if dt<=0:return
        frame_dt=float(dt)
        n=dims.n_radio
        cap=SOURCE_PHY_ACK_CAP if dims.route_mode==2 else 1
        for target in range(n):
            if nv_1.radio_alive[e,target]==wp.uint8(0):continue
            st=int(nv_1.state[e,target])
            if st==ST_TX or st==ST_TX_ACK:
                nh=int(nv_0.next_hop[e,target])
                ch=int(nv_0.dsdv_purge_due[e,target+2*n])
                p=_v337_main_tx_w(nv_0.frame_tx_power,nv_1.state,dims,e,target,tx_p)
                frame=2*target
                if nh>=0:
                    if nh!=target and nh<n:
                        _accumulate_frame_rx_v394(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.radio_alive,nv_1.rx_interf_energy,nv_1.rx_rf_exposure_v383,nv_1.state,dims,e,target,0,ch,p,nh,frame,frame_dt,tx_p,cap)
                else:
                    for rx in range(n):
                        if rx!=target:
                            _accumulate_frame_rx_v394(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.radio_alive,nv_1.rx_interf_energy,nv_1.rx_rf_exposure_v383,nv_1.state,dims,e,target,0,ch,p,rx,frame,frame_dt,tx_p,cap)
            for k in range(cap):
                ackidx=target+k*n
                if nv_0.direct_ack_end[e,ackidx]==NEVER_US:continue
                rx=int(nv_0.direct_ack_dst[e,ackidx])
                if rx<0 or rx>=n or rx==target:continue
                ch=int(nv_0.dsdv_purge_due[e,target+(3 if k==0 else 4+k)*n])
                p=ack_sidecar_w_v392(nv_0.direct_ack_power_v392,dims,e,target,k,tx_p)
                frame=2*target+1 if k==0 else 2*n+(k-1)*n+target
                _accumulate_frame_rx_v394(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.radio_alive,nv_1.rx_interf_energy,nv_1.rx_rf_exposure_v383,nv_1.state,dims,e,target,1+k,ch,p,rx,frame,frame_dt,tx_p,cap)
        for rx in range(n):
            if nv_1.radio_alive[e,rx]==wp.uint8(0):continue
            txing=int(nv_1.state[e,rx])==ST_TX or int(nv_1.state[e,rx])==ST_TX_ACK
            if not txing:
                for k in range(cap):
                    if nv_0.direct_ack_end[e,rx+k*n]!=NEVER_US:
                        txing=True
                        break
            if txing:
                nv_2.tx_union_airtime_us_v388[e,rx]+=dt
            elif dims.radio_listen_energy!=0 and (
                    dims.neighbor82_v377==0 or
                    nv_1.radio_in_blackout_v396[e,rx]==wp.uint8(0)):
                # V403: Neighbor82 radio in RF blackout cannot sense
                # CCA-busy energy. Preserve idle-listening POWER policy,
                # which is accounted separately by radio_energy_v383.
                wanted=_selected_cca_channel_v384(nv_0.active_slot,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_0.hello_pending,nv_0.now,nv_0.q_arrival,nv_0.q_count,nv_1.q_dst,nv_1.q_expiry,nv_1.q_order,nv_1.q_type,nv_1.q_used,nv_1.retries,nv_1.route_expiry,nv_1.route_hop,dims,e,rx) if dims.source_multichannel==0 else 0
                busy=float(0.0)
                b1=float(0.0)
                b6=float(0.0)
                b11=float(0.0)
                for other in range(n):
                    if other==rx or nv_1.radio_alive[e,other]==wp.uint8(0):continue
                    g=nv_0.gain[e,other,rx]
                    if g<=0.0:continue
                    st=int(nv_1.state[e,other])
                    if st==ST_TX or st==ST_TX_ACK:
                        ch=int(nv_0.dsdv_purge_due[e,other+2*n])
                        received=_v337_main_tx_w(nv_0.frame_tx_power,nv_1.state,dims,e,other,tx_p)*g
                        if dims.source_multichannel==0:
                            if _channel_overlaps_v323(0,wanted,ch)!=0:busy+=received
                        elif ch==1:b1+=received
                        elif ch==6:b6+=received
                        elif ch==11:b11+=received
                        else:nv_2.overflow[e]=wp.uint8(6)
                    for k in range(cap):
                        if nv_0.direct_ack_end[e,other+k*n]!=NEVER_US:
                            ch=int(nv_0.dsdv_purge_due[e,other+(3 if k==0 else 4+k)*n])
                            received=ack_sidecar_w_v392(nv_0.direct_ack_power_v392,dims,e,other,k,tx_p)*g
                            if dims.source_multichannel==0:
                                if _channel_overlaps_v323(0,wanted,ch)!=0:busy+=received
                            elif ch==1:b1+=received
                            elif ch==6:b6+=received
                            elif ch==11:b11+=received
                            else:nv_2.overflow[e]=wp.uint8(6)
                # RX can decode a signal weaker than the CCA threshold.
                # This changes billing only; MAC carrier sensing keeps cca_th.
                rx_threshold=wp.min(cca_th,decode_th) if decode_th>0.0 else cca_th
                if (busy>=rx_threshold or (dims.source_multichannel!=0 and
                        (b1>=rx_threshold or b6>=rx_threshold or b11>=rx_threshold))):
                    nv_1.rx_decoded_airtime_us[e,rx]+=dt
        nv_1.rx_interf_last_us[e,0]=until_us

    @wp.func
    def _source_overlap_energy_v319(nv_0: NV418_source_overlap_energy_v319_0,nv_1: NV418_source_overlap_energy_v319_1,dims:SimDimsV67,e:int,
                                    until_us:int,tx_p:float):
        _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=nv_0.active_slot,direct_ack_dst=nv_0.direct_ack_dst,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_0.hello_pending,next_hop=nv_0.next_hop,now=nv_0.now,q_arrival=nv_0.q_arrival,q_count=nv_0.q_count),NV411_source_overlap_energy_v384_1(q_dst=nv_0.q_dst,q_expiry=nv_0.q_expiry,q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,radio_in_blackout_v396=nv_1.radio_in_blackout_v396,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_1.route_hop,rx_decoded_airtime_us=nv_1.rx_decoded_airtime_us,rx_interf_energy=nv_1.rx_interf_energy,rx_interf_last_us=nv_1.rx_interf_last_us,rx_rf_exposure_v383=nv_1.rx_rf_exposure_v383,state=nv_1.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=nv_1.tx_union_airtime_us_v388,overflow=nv_0.overflow),dims,e,until_us,tx_p,float(UAVNETSIM_CCA_W))

    @wp.func
    def _source_frame_sinr_v319(nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_rx_interf_energy: wp.array2d(dtype=wp.float32),nb_rx_rf_exposure_v383: wp.array2d(dtype=wp.float32),dims:SimDimsV67,e:int,
                 tx:int,rx:int,kind:int,duration:int,noise_w:float,
                 gain:wp.array3d(dtype=wp.float32),frame_power:wp.array2d(dtype=wp.float32),
                 ack_power:wp.array2d(dtype=wp.float32),radio_state:wp.array2d(dtype=wp.int8),
                 base_w:float)->float:
        if nb_radio_alive[e,tx]==wp.uint8(0) or nb_radio_alive[e,rx]==wp.uint8(0):
            return 0.0
        n=dims.n_radio
        frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
        idx=n+frame*n+rx
        sig=nb_rx_rf_exposure_v383[e,idx]
        if sig<=0.0:return 0.0
        dt=float(wp.max(1,duration))
        # Exposure remains a sticky validity marker for any in-frame blackout.
        # Desired power uses the captured TX setting and the gain at decode.
        g=gain[e,tx,rx]
        if g<=0.0:return 0.0
        power=_v337_main_tx_w(frame_power,radio_state,dims,e,tx,base_w)
        if kind>0:
            power=ack_sidecar_w_v392(ack_power,dims,e,tx,kind-1,base_w)
        return (power*g)/(noise_w+nb_rx_interf_energy[e,idx]/dt)
