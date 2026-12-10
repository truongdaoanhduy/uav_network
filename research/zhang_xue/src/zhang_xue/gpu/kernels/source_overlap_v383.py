"""Overlap RF exposure and decode-time gains, matching pinned UavNetSim."""
from zhang_xue.gpu.state_v67 import (HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
    SOURCE_PHY_ACK_CAP, NEVER_US, ST_TX, ST_TX_ACK, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, UAVNETSIM_CCA_W)
from .frame_rf_v383 import _v337_main_tx_w
from .ack_rf_v383 import ack_tx_w_v383

if HAS_WARP:
    @wp.func
    def _accumulate_rf_v383(s: NetworkBuffersV67, dims: SimDimsV67, e: int, dt: float, tx_p: float):
        # RF power*time, indexed by target frame and interferer transmitter.
        # No gain is frozen here: pinned Channel._evaluate queries all links
        # at RX end, including frames which completed earlier.
        n=dims.n_radio
        cap=SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
        for target in range(n):
            for kind in range(1+cap):
                active=int(s.state[e,target]) == ST_TX or int(s.state[e,target]) == ST_TX_ACK
                ch=int(s.dsdv_purge_due[e,target+2*n])
                if kind > 0:
                    k=kind-1
                    active=s.direct_ack_end[e,target+k*n] != NEVER_US
                    ch=int(s.dsdv_purge_due[e,target+(3 if k==0 else 4+k)*n])
                if not active:
                    continue
                frame=2*target if kind==0 else (2*target+1 if kind==1 else 2*n+(kind-2)*n+target)
                for other in range(n):
                    if s.radio_alive[e,other]==wp.uint8(0):
                        continue
                    power=float(0.0)
                    st=int(s.state[e,other])
                    if st==ST_TX or st==ST_TX_ACK:
                        och=int(s.dsdv_purge_due[e,other+2*n])
                        if (dims.source_multichannel==0 or wp.abs(ch-och)<5) and not (target==other and kind==0):
                            power+=_v337_main_tx_w(s,dims,e,other,tx_p)
                    for k in range(cap):
                        if s.direct_ack_end[e,other+k*n] != NEVER_US:
                            och=int(s.dsdv_purge_due[e,other+(3 if k==0 else 4+k)*n])
                            if (dims.source_multichannel==0 or wp.abs(ch-och)<5) and not (target==other and kind==1+k):
                                power+=ack_tx_w_v383(dims,tx_p)
                    s.rx_rf_exposure_v383[e,n+frame*n+other]+=power*dt

    @wp.func
    def _source_overlap_energy_v384(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, until_us: int, tx_p: float, cca_th: float,
    ):
        """Accumulate source overlaps before any transmission-set change.

        RF exposure is authoritative for source SINR; the previous received
        energy array remains a historical diagnostic for existing probes.
        Decode-time gains apply to every contributing transmitter.
        """
        prior = s.rx_interf_last_us[e,0]
        dt = until_us-prior
        if dt <= 0:
            return
        # Algebraically exact source Channel._evaluate overlap integral:
        # sum of active co-channel frame powers at each RX, less the desired
        # frame's own power. Cache the aggregate once per RX and channel.
        # Avoid 8 ACK slots × 8 ACK slots × N^3 repeated scans.
        frame_dt=float(dt)
        n=dims.n_radio
        ack_cap=SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
        _accumulate_rf_v383(s,dims,e,frame_dt,tx_p)
        for rx in range(n):
            if s.radio_alive[e,rx] == wp.uint8(0):
                continue
            # Energy uses the UNION of RF-busy intervals. Main TX or ACK
            # sidecar on this same radio suppresses receive-energy debit.
            rx_txing = (int(s.state[e,rx]) == ST_TX or int(s.state[e,rx]) == ST_TX_ACK)
            p_ch1=float(0.0)
            p_ch6=float(0.0)
            p_ch11=float(0.0)
            for other in range(n):
                if s.radio_alive[e,other]==wp.uint8(0):
                    continue
                main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
                rx_main=main_w if rx==other else main_w*s.gain[e,other,rx]
                rx_ack=ack_tx_w_v383(dims,tx_p) if rx==other else ack_tx_w_v383(dims,tx_p)*s.gain[e,other,rx]
                if int(s.state[e,other]) == ST_TX or int(s.state[e,other]) == ST_TX_ACK:
                    ch=int(s.dsdv_purge_due[e,other+2*n])
                    if ch == SOURCE_CH_0:
                        p_ch1+=rx_main
                    elif ch == SOURCE_CH_1:
                        p_ch6+=rx_main
                    elif ch == SOURCE_CH_2:
                        p_ch11+=rx_main
                for k in range(ack_cap):
                    ack_index=other+k*n
                    if s.direct_ack_end[e,ack_index] != NEVER_US:
                        if other == rx:
                            rx_txing = True
                        ch_index=other+(3 if k==0 else 4+k)*n
                        ch=int(s.dsdv_purge_due[e,ch_index])
                        if ch == SOURCE_CH_0:
                            p_ch1+=rx_ack
                        elif ch == SOURCE_CH_1:
                            p_ch6+=rx_ack
                        elif ch == SOURCE_CH_2:
                            p_ch11+=rx_ack
            if rx_txing:
                s.tx_union_airtime_us_v388[e,rx] += dt
            if dims.radio_listen_energy != 0 and not rx_txing:
                # One radio, one busy-listen debit per microsecond; never add
                # per decoded packet. Covers failed RX and overheard frames.
                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
                if busy_rf_w >= cca_th:
                    s.rx_decoded_airtime_us[e,rx] += dt
            for target in range(n):
                if target == rx:
                    continue
                desired_power=_v337_main_tx_w(s,dims,e,target,tx_p)*s.gain[e,target,rx]
                if int(s.state[e,target]) == ST_TX or int(s.state[e,target]) == ST_TX_ACK:
                    nh=int(s.next_hop[e,target])
                    if nh < 0 or nh == rx:
                        ch=int(s.dsdv_purge_due[e,target+2*n])
                        aggregate=p_ch1 if ch == SOURCE_CH_0 else (p_ch6 if ch==SOURCE_CH_1 else p_ch11)
                        interference=wp.max(0.0,aggregate-desired_power)
                        idx=n+2*target*n+rx
                        s.rx_interf_energy[e,idx]+=interference*frame_dt
                for k in range(ack_cap):
                    ack_index=target+k*n
                    if s.direct_ack_end[e,ack_index] == NEVER_US or int(s.direct_ack_dst[e,ack_index]) != rx:
                        continue
                    ch_index=target+(3 if k==0 else 4+k)*n
                    ch=int(s.dsdv_purge_due[e,ch_index])
                    aggregate=p_ch1 if ch == SOURCE_CH_0 else (p_ch6 if ch==SOURCE_CH_1 else p_ch11)
                    interference=wp.max(0.0,aggregate-ack_tx_w_v383(dims,tx_p)*s.gain[e,target,rx])
                    if k==0:
                        idx=n+(2*target+1)*n+rx
                    else:
                        idx=n+2*n*n+((k-1)*n+target)*n+rx
                    s.rx_interf_energy[e,idx]+=interference*frame_dt
        s.rx_interf_last_us[e,0]=until_us

    @wp.func
    def _source_overlap_energy_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, until_us: int, tx_p: float,
    ):
        # Frozen V319 compatibility for source parity tests and callers.
        # Runtime V384 calls _v384 with the live effective CCA threshold.
        _source_overlap_energy_v384(s,dims,e,until_us,tx_p,float(UAVNETSIM_CCA_W))

    @wp.func
    def _source_frame_sinr_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int,
        tx: int, rx: int, kind: int, duration: int, noise_w: float,
    ) -> float:
        n=dims.n_radio
        frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
        received=float(0.0)
        for other in range(n):
            gain=1.0 if other==rx else s.gain[e,other,rx]
            received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
        effective_interference=received/float(wp.max(1,duration))
        desired_w = (_v337_main_tx_w(s,dims,e,tx,s.tx_power_current[e])
                     if kind == 0 else ack_tx_w_v383(dims,s.tx_power_current[e]))
        desired = desired_w * s.gain[e,tx,rx]
        return desired / (noise_w + effective_interference)

