"""Instantaneous RF gain integration, source 802.11b CCA, PHY ACK & RX energy.

The 10ms dynamic PHY resolution is an explicit approximation; unlike the
historical decode-time-only formula, stored exposure is always gain weighted.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.state_v67 import (HAS_WARP,wp,NetworkBuffersV67,SimDimsV67,
        SOURCE_PHY_ACK_CAP,NEVER_US,ST_TX,ST_TX_ACK,UAVNETSIM_CCA_W)
    from .frame_rf_v383 import _v337_main_tx_w
    from .ack_rf_v383 import ack_sidecar_w_v392
    from .mac_storage_v383 import _channel_overlaps_v323,_selected_cca_channel_v384

    @wp.func
    def _accumulate_frame_rx_v394(s:NetworkBuffersV67,dims:SimDimsV67,e:int,
            target:int,kind:int,ch:int,desired_w:float,rx:int,frame:int,
            frame_dt:float,tx_p:float,ack_cap:int):
        n=dims.n_radio
        idx=n+frame*n+rx
        if s.radio_alive[e,rx]==wp.uint8(0):
            s.rx_rf_exposure_v383[e,idx]=-1.0
            return
        gain=s.gain[e,target,rx]
        if gain<=0.0:
            # Signal cannot survive a blackout occurring at any time in frame.
            s.rx_rf_exposure_v383[e,idx]=-1.0
        elif s.rx_rf_exposure_v383[e,idx]>=0.0:
            s.rx_rf_exposure_v383[e,idx]+=desired_w*gain*frame_dt
        interference=float(0.0)
        for other in range(n):
            if s.radio_alive[e,other]==wp.uint8(0):continue
            g_int=1.0 if other==rx else s.gain[e,other,rx]
            if g_int<=0.0:continue
            st=int(s.state[e,other])
            if (st==ST_TX or st==ST_TX_ACK) and not (other==target and kind==0):
                och=int(s.dsdv_purge_due[e,other+2*n])
                if _channel_overlaps_v323(dims.source_multichannel,ch,och)!=0:
                    interference+=_v337_main_tx_w(s,dims,e,other,tx_p)*g_int
            for k in range(ack_cap):
                if s.direct_ack_end[e,other+k*n]!=NEVER_US and not (other==target and kind==1+k):
                    och=int(s.dsdv_purge_due[e,other+(3 if k==0 else 4+k)*n])
                    if _channel_overlaps_v323(dims.source_multichannel,ch,och)!=0:
                        interference+=ack_sidecar_w_v392(s,dims,e,other,k,tx_p)*g_int
        s.rx_interf_energy[e,idx]+=interference*frame_dt

    @wp.func
    def _source_overlap_energy_v384(s:NetworkBuffersV67,dims:SimDimsV67,e:int,
                                    until_us:int,tx_p:float,cca_th:float):
        dt=until_us-s.rx_interf_last_us[e,0]
        if dt<=0:return
        frame_dt=float(dt)
        n=dims.n_radio
        cap=SOURCE_PHY_ACK_CAP if dims.route_mode==2 else 1
        for target in range(n):
            if s.radio_alive[e,target]==wp.uint8(0):continue
            st=int(s.state[e,target])
            if st==ST_TX or st==ST_TX_ACK:
                nh=int(s.next_hop[e,target])
                ch=int(s.dsdv_purge_due[e,target+2*n])
                p=_v337_main_tx_w(s,dims,e,target,tx_p)
                frame=2*target
                if nh>=0:
                    if nh!=target and nh<n:
                        _accumulate_frame_rx_v394(s,dims,e,target,0,ch,p,nh,frame,frame_dt,tx_p,cap)
                else:
                    for rx in range(n):
                        if rx!=target:
                            _accumulate_frame_rx_v394(s,dims,e,target,0,ch,p,rx,frame,frame_dt,tx_p,cap)
            for k in range(cap):
                ackidx=target+k*n
                if s.direct_ack_end[e,ackidx]==NEVER_US:continue
                rx=int(s.direct_ack_dst[e,ackidx])
                if rx<0 or rx>=n or rx==target:continue
                ch=int(s.dsdv_purge_due[e,target+(3 if k==0 else 4+k)*n])
                p=ack_sidecar_w_v392(s,dims,e,target,k,tx_p)
                frame=2*target+1 if k==0 else 2*n+(k-1)*n+target
                _accumulate_frame_rx_v394(s,dims,e,target,1+k,ch,p,rx,frame,frame_dt,tx_p,cap)
        for rx in range(n):
            if s.radio_alive[e,rx]==wp.uint8(0):continue
            txing=int(s.state[e,rx])==ST_TX or int(s.state[e,rx])==ST_TX_ACK
            if not txing:
                for k in range(cap):
                    if s.direct_ack_end[e,rx+k*n]!=NEVER_US:
                        txing=True
                        break
            if txing:
                s.tx_union_airtime_us_v388[e,rx]+=dt
            elif dims.radio_listen_energy!=0:
                wanted=_selected_cca_channel_v384(s,dims,e,rx)
                busy=float(0.0)
                for other in range(n):
                    if other==rx or s.radio_alive[e,other]==wp.uint8(0):continue
                    g=s.gain[e,other,rx]
                    if g<=0.0:continue
                    st=int(s.state[e,other])
                    if st==ST_TX or st==ST_TX_ACK:
                        ch=int(s.dsdv_purge_due[e,other+2*n])
                        if _channel_overlaps_v323(dims.source_multichannel,wanted,ch)!=0:
                            busy+=_v337_main_tx_w(s,dims,e,other,tx_p)*g
                    for k in range(cap):
                        if s.direct_ack_end[e,other+k*n]!=NEVER_US:
                            ch=int(s.dsdv_purge_due[e,other+(3 if k==0 else 4+k)*n])
                            if _channel_overlaps_v323(dims.source_multichannel,wanted,ch)!=0:
                                busy+=ack_sidecar_w_v392(s,dims,e,other,k,tx_p)*g
                if busy>=cca_th:s.rx_decoded_airtime_us[e,rx]+=dt
        s.rx_interf_last_us[e,0]=until_us

    @wp.func
    def _source_overlap_energy_v319(s:NetworkBuffersV67,dims:SimDimsV67,e:int,
                                    until_us:int,tx_p:float):
        _source_overlap_energy_v384(s,dims,e,until_us,tx_p,float(UAVNETSIM_CCA_W))

    @wp.func
    def _source_frame_sinr_v319(s:NetworkBuffersV67,dims:SimDimsV67,e:int,
                 tx:int,rx:int,kind:int,duration:int,noise_w:float)->float:
        if s.radio_alive[e,tx]==wp.uint8(0) or s.radio_alive[e,rx]==wp.uint8(0):
            return 0.0
        n=dims.n_radio
        frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
        idx=n+frame*n+rx
        sig=s.rx_rf_exposure_v383[e,idx]
        if sig<=0.0:return 0.0
        dt=float(wp.max(1,duration))
        return (sig/dt)/(noise_w+s.rx_interf_energy[e,idx]/dt)
