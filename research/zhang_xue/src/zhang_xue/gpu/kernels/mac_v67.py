"""v6.7/v7.1 Parameterized Warp MAC Device Functions (Zero-Copy FIFO, Data-Mule, UavNetSim PHY)."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
    from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383, ack_tx_w_v392, ack_sidecar_w_v392
    from .frame_rf_v383 import _v337_main_tx_w
    from .source_overlap_v383 import _source_overlap_energy_v319, _source_overlap_energy_v384, _source_frame_sinr_v319

    from .pdr_v251 import pdr_receive_v251, pdr_receive_source_v329

    from zhang_xue.gpu.state_v67 import (
        HAS_WARP,
        HELLO_V89_TX_US,
        E2E_ACK_FRAME_US,
        NEVER_US,
        PKT_DATA,
        PKT_E2E_ACK,
        PKT_TTL_US,
        SOURCE_ATTEMPT_CAP,
        V329_DELIVERED_WORDS,
        SOURCE_PHY_ACK_CAP,
        DSDV_CTRL_CAP,
        SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2,
        SOURCE_CHANNEL_OVERLAP_LIMIT,
        ROUTE_TTL_US,
        ST_BACKOFF,
        ST_DIFS,
        ST_IDLE,
        ST_SIFS,
        ST_TX,
        ST_TX_ACK,
        ST_WAIT_ACK,
        TX_MAC_ACK_US,
        NetworkBuffersV67,
        SimDimsV67,
        wp,
    )

    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251
    from zhang_xue.gpu.kernels.routing_v312 import _v312_handle_hello

    from .mac_storage_v383 import (_rand_slot_v67, _channel_next_v323, _channel_overlaps_v323, _selected_cca_channel_v384, _qpush_v67, _qpop_pos_v67, _promote_pos_v67, _dedup_seen_v67, _v329_exact_delivered, _source_attempt_bucket_v318, _source_attempts_used_v395)

    from .mac_delivery_v383 import (_handle_hello_v67, _deliver_data_v67, _deliver_e2e_ack_v67)

    @wp.func
    def _sum_interf_v67(
        nb_direct_ack_end: wp.array2d(dtype=wp.int32),nb_direct_ack_power_v392: wp.array2d(dtype=wp.float32),nb_dsdv_purge_due: wp.array2d(dtype=wp.int32),nb_frame_tx_power: wp.array2d(dtype=wp.float32),nb_gain: wp.array3d(dtype=wp.float32),nb_now: wp.array(dtype=wp.int32),nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_rx_lock_direct_ack: wp.array2d(dtype=wp.uint8),nb_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
    ) -> float:
        tot = float(0.0)
        wanted_channel = int(nb_dsdv_purge_due[e,excl+2*dims.n_radio])
        if nb_rx_lock_direct_ack[e,rx] == wp.uint8(1):
            wanted_channel = int(nb_dsdv_purge_due[e,excl+3*dims.n_radio])
        for o in range(dims.n_radio):
            if o == rx or nb_radio_alive[e, o] == wp.uint8(0):
                continue
            st = int(nb_state[e, o])
            main_active = st == ST_TX or st == ST_TX_ACK
            # Original PHY frames (including multiple independent ACK sidecars)
            # contribute their own received power when their channels overlap.
            if main_active and _channel_overlaps_v323(dims.source_multichannel,wanted_channel,int(nb_dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or nb_rx_lock_direct_ack[e, rx] == wp.uint8(1)):
                tot += _v337_main_tx_w(nb_frame_tx_power,nb_state,dims, e, o, tx_p) * nb_gain[e, o, rx]
            ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
            for ack_k in range(ack_cap):
                ack_idx=o+ack_k*dims.n_radio
                ack_active=nb_direct_ack_end[e,ack_idx] > nb_now[e] and nb_direct_ack_end[e,ack_idx] != NEVER_US
                channel_idx=o+(3 if ack_k==0 else 4+ack_k)*dims.n_radio
                if ack_active and _channel_overlaps_v323(dims.source_multichannel,wanted_channel,int(nb_dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or nb_rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
                    tot += ack_sidecar_w_v392(nb_direct_ack_power_v392,dims,e,o,ack_k,tx_p) * nb_gain[e,o,rx]
        return tot

    @wp.func
    def _flush_rx_interf_v307(nb_rx_interf_energy: wp.array2d(dtype=wp.float32),nb_rx_interf_inst: wp.array2d(dtype=wp.float32),nb_rx_interf_last_us: wp.array2d(dtype=wp.int32),nb_rx_sig: wp.array2d(dtype=wp.float32),nb_rx_sig_energy: wp.array2d(dtype=wp.float32), e: int, rx: int, t: int):
        # Integrate over the prior constant-active-transmitter segment.
        dt = t - nb_rx_interf_last_us[e, rx]
        if dt > 0:
            fdt = float(dt)
            nb_rx_interf_energy[e, rx] = nb_rx_interf_energy[e, rx] + nb_rx_interf_inst[e, rx] * fdt
            nb_rx_sig_energy[e, rx] = nb_rx_sig_energy[e, rx] + nb_rx_sig[e, rx] * fdt
            nb_rx_interf_last_us[e, rx] = t

    @wp.func
    def _refresh_interf_v307(nb_direct_ack_end: wp.array2d(dtype=wp.int32),nb_direct_ack_power_v392: wp.array2d(dtype=wp.float32),nb_dsdv_purge_due: wp.array2d(dtype=wp.int32),nb_frame_tx_power: wp.array2d(dtype=wp.float32),nb_gain: wp.array3d(dtype=wp.float32),nb_now: wp.array(dtype=wp.int32),nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_rx_interf_inst: wp.array2d(dtype=wp.float32),nb_rx_lock: wp.array2d(dtype=wp.int8),nb_rx_lock_direct_ack: wp.array2d(dtype=wp.uint8),nb_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67, e: int, tx_p: float):
        for rx in range(dims.n_radio):
            locked_tx = int(nb_rx_lock[e,rx])
            if locked_tx >= 0:
                nb_rx_interf_inst[e,rx] = _sum_interf_v67(nb_direct_ack_end,nb_direct_ack_power_v392,nb_dsdv_purge_due,nb_frame_tx_power,nb_gain,nb_now,nb_radio_alive,nb_rx_lock_direct_ack,nb_state,dims,e,rx,locked_tx,tx_p)

    @wp.func
    def _busy_v67(
        nv_0: NV411_busy_v67_0,nv_1: NV411_busy_v67_1, dims: SimDimsV67, e: int, r: int, tx_p: float, cca_th: float,
    ) -> int:
        if int(nv_1.state[e, r]) == ST_TX or int(nv_1.state[e, r]) == ST_TX_ACK:
            return 1
        # V418: UavNetSim Channel.is_busy_for excludes self direct-ACK.
        tot = float(0.0)
        wanted = _selected_cca_channel_v384(nv_0.active_slot,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_0.hello_pending,nv_0.now,nv_0.q_arrival,nv_0.q_count,nv_0.q_dst,nv_0.q_expiry,nv_1.q_order,nv_1.q_type,nv_1.q_used,nv_1.retries,nv_1.route_expiry,nv_1.route_hop,dims,e,r)
        for o in range(dims.n_radio):
            if o != r and nv_1.radio_alive[e, o] != wp.uint8(0):
                st = int(nv_1.state[e, o])
                if (st == ST_TX or st == ST_TX_ACK) and _channel_overlaps_v323(dims.source_multichannel,wanted,int(nv_0.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0:
                    tot += _v337_main_tx_w(nv_0.frame_tx_power,nv_1.state,dims,e,o,tx_p) * nv_0.gain[e, o, r]
                # Original UavNetSim Channel.is_busy_for sees network-layer
                # ACK direct Phy transmissions independently from MAC DATA.
                ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
                for ack_slot in range(ack_cap):
                    ack_idx=o+ack_slot*dims.n_radio
                    ch_idx=o+(3 if ack_slot==0 else 4+ack_slot)*dims.n_radio
                    if nv_0.direct_ack_end[e,ack_idx] > nv_0.now[e] and nv_0.direct_ack_end[e,ack_idx] != NEVER_US and _channel_overlaps_v323(dims.source_multichannel,wanted,int(nv_0.dsdv_purge_due[e,ch_idx])) != 0:
                        tot += ack_sidecar_w_v392(nv_0.direct_ack_power_v392,dims,e,o,ack_slot,tx_p)*nv_0.gain[e,o,r]
        return 1 if tot >= cca_th else 0

    @wp.func
    def _start_v67(
        nv_0: NV418_start_v67_0,nv_1: NV418_start_v67_1,nv_2: NV418_start_v67_2,nv_3: NV418_start_v67_3, dims: SimDimsV67, e: int, tx: int, dur: int,
        nh: int, is_ack: int, pid: int, tx_p: float, cca_th: float, noise_w: float, snr_th: float,
        ready_mask: wp.uint32,
    ):
        # D4-01: full retry registry must fail before changing packet/PHY state.
        attempt_bucket=int(-1)
        attempt_org=int(-1)
        attempt_seq=int(0)
        if dims.route_mode==2 and nh>=0 and is_ack==0:
            slot0=int(nv_0.active_slot[e,tx])
            if slot0>=0 and int(nv_1.q_type[e,tx,slot0])==PKT_DATA:
                attempt_org=int(nv_1.q_src[e,tx,slot0]);attempt_seq=int(nv_1.q_seq[e,tx,slot0])
                if attempt_org>=0 and attempt_org<dims.n_radio and attempt_seq>0:
                    attempt_bucket=_source_attempt_bucket_v318(nv_2.source_attempt_expiry,nv_2.source_attempt_key,e,tx,attempt_org,attempt_seq,nv_1.now[e])
                    if attempt_bucket<0:
                        nv_1.overflow[e]=wp.uint8(1)
                        return
        nv_3.tx_power_current[e] = tx_p
        if dims.overlap_weighted_sinr_optin != 0:
            # Flush ongoing locks before changing active transmitters.
            for rx in range(dims.n_radio):
                if int(nv_2.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(nv_2.rx_interf_energy,nv_2.rx_interf_inst,nv_2.rx_interf_last_us,nv_2.rx_sig,nv_2.rx_sig_energy,e,rx,nv_1.now[e])
        if dims.route_mode == 2:
            for rx in range(dims.n_radio):
                # All receiver-target overlaps are stored independent of any
                # other already-active frame, matching original Channel().
                idx = dims.n_radio + 2 * tx * dims.n_radio + rx
                nv_2.rx_interf_energy[e, idx] = 0.0
                nv_2.rx_rf_exposure_v383[e, idx] = 0.0
        # Snapshot broadcast telemetry when the frame actually starts.
        # The active frame keeps these bytes even if flight advances next tick.
        if nh < 0 and is_ack == 0 and (dims.enable_peer_telemetry != 0 or dims.route_mode == 1):
            nv_0.hello_active_at_us[e, tx] = nv_1.now[e]
            if dims.route_mode == 1:
                for k in range(3):
                    nv_0.hello_active_xyz[e, tx, k] = nv_2.route_xyz[e, tx, k]
            for k in range(4):
                nv_0.hello_active_pose[e, tx, k] = nv_0.hello_offer_pose[e, tx, k]
        # Source: mac/csma_ca.py calls pkd.increase_ttl() immediately
        # before every unicast DATA attempt, including retransmissions.
        if dims.route_mode != 0 and nh >= 0 and is_ack == 0:
            slot = int(nv_0.active_slot[e, tx])
            if slot >= 0 and int(nv_1.q_type[e, tx, slot]) == PKT_DATA:
                # A timeout is NOT a transmitted retry. Increment only when
                # a second (or later) DATA RF frame actually starts on-air.
                prev_attempts=int(0)
                if dims.route_mode==2 and attempt_bucket>=0:
                    if (nv_2.source_attempt_key[e,tx,attempt_org,attempt_bucket]==attempt_seq
                            and nv_2.source_attempt_expiry[e,tx,attempt_org,attempt_bucket]>nv_1.now[e]):
                        prev_attempts=int(nv_2.source_attempt_count[e,tx,attempt_org,attempt_bucket])
                if int(nv_1.retries[e,tx])>0 or prev_attempts>0:
                    wp.atomic_add(nv_3.stats_retransmit_started_v393,e,1)
                nv_1.q_upstream_ttl[e,tx,slot]=wp.uint16(wp.min(65535,int(nv_1.q_upstream_ttl[e,tx,slot])+1))
                if dims.route_mode==2 and attempt_bucket>=0:
                    if prev_attempts==0:
                        nv_2.source_attempt_count[e,tx,attempt_org,attempt_bucket]=wp.uint8(0)
                    nv_2.source_attempt_key[e,tx,attempt_org,attempt_bucket]=attempt_seq
                    nv_2.source_attempt_expiry[e,tx,attempt_org,attempt_bucket]=nv_1.q_expiry[e,tx,slot]
                    nv_2.source_attempt_count[e,tx,attempt_org,attempt_bucket]=wp.uint8(
                        wp.min(255,int(nv_2.source_attempt_count[e,tx,attempt_org,attempt_bucket])+1))
            elif (slot>=0 and dims.neighbor82_v377!=0 and
                  int(nv_1.q_type[e,tx,slot])==PKT_E2E_ACK):
                nv_1.q_upstream_ttl[e,tx,slot]=wp.uint16(
                    wp.min(65535,int(nv_1.q_upstream_ttl[e,tx,slot])+1))
        # Half-duplex: starting TX corrupts any frame currently locked on this radio.
        if int(nv_2.rx_lock[e, tx]) >= 0:
            nv_2.rx_corrupt[e, tx] = wp.uint8(1)
        if is_ack == 1:
            nv_0.dsdv_purge_due[e,tx + 2*dims.n_radio] = nv_0.dsdv_purge_due[e,tx + 4*dims.n_radio]
        elif nh >= 0:
            slot_ch = int(nv_0.active_slot[e,tx])
            if slot_ch >= 0:
                nv_0.dsdv_purge_due[e,tx + 2*dims.n_radio] = nv_1.q_expiry[e,tx,slot_ch + 2*dims.q_cap]
        # V373: each transmitted ACK uses the explicit ACK RF setting.
        # Queued E2E ACK and legacy MAC ACK are on the main channel.
        # Direct ACK sidecars use the same power in source-specific PHY paths.
        active_power=tx_p
        if is_ack == 1:
            active_power=ack_tx_w_v392(nv_0.ack_power_setting_v392,dims,e,tx,tx_p)
        if dims.hello_power_control != 0 and nh < 0 and is_ack == 0:
            active_power=nv_1.hello_power_setting[e,tx]
        elif nh >= 0 and is_ack == 0:
            active_slot=int(nv_0.active_slot[e,tx])
            if active_slot>=0 and int(nv_1.q_type[e,tx,active_slot])==PKT_E2E_ACK:
                active_power=ack_tx_w_v392(nv_0.ack_power_setting_v392,dims,e,tx,tx_p)
            elif dims.data_power_control != 0 and active_slot>=0 and int(nv_1.q_type[e,tx,active_slot])==PKT_DATA:
                # Retransmissions snapshot the DATA setting at each TX start.
                active_power=nv_0.data_power_setting[e,tx]
        nv_0.frame_tx_power[e,tx]=active_power
        # HELLO tx_channel populated from control FIFO before _start.
        nv_2.state[e, tx] = wp.int8(ST_TX_ACK if is_ack == 1 else ST_TX)
        nv_0.deadline[e, tx] = nv_1.now[e] + dur
        nv_1.next_hop[e, tx] = wp.int8(nh)
        nv_3.tx_pkt_id[e, tx] = pid
        rx_lock_th = cca_th if dims.rx_lock_on_cca != 0 else (noise_w * snr_th)
        for rx in range(dims.n_radio):
            if rx == tx or nv_1.radio_alive[e, rx] == wp.uint8(0):
                continue
            p_rx = active_power * nv_0.gain[e, tx, rx]
            # All contenders were selected from the same pre-start channel.
            # A same-slot contender cannot hear a frame that starts with it.
            same_slot = (ready_mask & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0)
            if not same_slot and _busy_v67(NV411_busy_v67_0(active_slot=nv_0.active_slot,direct_ack_end=nv_0.direct_ack_end,direct_ack_power_v392=nv_0.direct_ack_power_v392,dsdv_ctrl_arrival=nv_0.dsdv_ctrl_arrival,dsdv_ctrl_head=nv_0.dsdv_ctrl_head,dsdv_ctrl_ids=nv_0.dsdv_ctrl_ids,dsdv_purge_due=nv_0.dsdv_purge_due,frame_tx_power=nv_0.frame_tx_power,gain=nv_0.gain,hello_pending=nv_1.hello_pending,now=nv_1.now,q_arrival=nv_1.q_arrival,q_count=nv_1.q_count,q_dst=nv_1.q_dst,q_expiry=nv_1.q_expiry),NV411_busy_v67_1(q_order=nv_1.q_order,q_type=nv_1.q_type,q_used=nv_1.q_used,radio_alive=nv_1.radio_alive,retries=nv_1.retries,route_expiry=nv_1.route_expiry,route_hop=nv_2.route_hop,state=nv_2.state), dims, e, rx, tx_p, cca_th) != 0:
                rst = int(nv_2.state[e, rx])
                if dims.route_mode == 2 and is_ack == 0 and (rst == ST_DIFS or rst == ST_BACKOFF):
                    # UavNetSim CsmaCa.listen polls every 1us. For DATA/HELLO
                    # the SimPy resource-grant at the same timestamp occurs
                    # after an already-scheduled listener probe; the first
                    # observable busy probe is the next 1us tick.
                    due = nv_1.now[e] + 1
                    if due < nv_2.source_listen_poll_due[e,rx]:
                        nv_2.source_listen_poll_due[e,rx] = due
                elif rst == ST_DIFS:
                    nv_2.state[e, rx] = wp.int8(ST_IDLE)
                    nv_0.deadline[e, rx] = NEVER_US
                elif rst == ST_BACKOFF:
                    rem = nv_0.deadline[e, rx] - nv_1.now[e]
                    nv_0.backoff_rem[e, rx] = rem if rem > 0 else 0
                    nv_0.frozen[e, rx] = wp.uint8(1)
                    nv_2.state[e, rx] = wp.int8(ST_IDLE)
                    nv_0.deadline[e, rx] = NEVER_US
            if dims.route_mode == 2:
                # Original SimPy evaluates EACH overlapping PHY target at its
                # own end; a single receiver lock would lose late strong DATA.
                continue
            if int(nv_2.state[e, rx]) == ST_TX or int(nv_2.state[e, rx]) == ST_TX_ACK:
                continue
            if int(nv_2.rx_lock[e, rx]) < 0:
                if p_rx >= rx_lock_th:
                    nv_2.rx_lock[e, rx] = wp.int8(tx)
                    nv_2.rx_lock_direct_ack[e, rx] = wp.uint8(0)
                    nv_2.rx_corrupt[e, rx] = wp.uint8(0)
                    nv_2.rx_sig[e, rx] = p_rx
                    nv_2.rx_interf[e, rx] = _sum_interf_v67(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.now,nv_1.radio_alive,nv_2.rx_lock_direct_ack,nv_2.state, dims, e, rx, tx, tx_p)
                    if dims.overlap_weighted_sinr_optin != 0:
                        nv_2.rx_lock_dur_us[e,rx] = dur
                        nv_2.rx_interf_last_us[e,rx] = nv_1.now[e]
                        nv_2.rx_interf_energy[e,rx] = 0.0
                        nv_2.rx_sig_energy[e,rx] = 0.0
            else:
                # V165 opt-in strongest-SINR capture ONLY for simultaneous
                # preselected contenders from the same DCF slot.
                # Do NOT allow a late-arriving frame to preempt the receiver:
                # late-capture requires separately modeled preamble/SFD sync.
                # This path is unreachable at enable_strongest_capture=0:
                # the complete frozen first-acquired lock behavior is preserved.
                locked_tx = int(nv_2.rx_lock[e, rx])
                old_same_slot = (ready_mask & (wp.uint32(1) << wp.uint32(locked_tx))) != wp.uint32(0)
                if dims.enable_strongest_capture != 0 and old_same_slot and p_rx > nv_2.rx_sig[e, rx]:
                    candidate_interf = _sum_interf_v67(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.now,nv_1.radio_alive,nv_2.rx_lock_direct_ack,nv_2.state, dims, e, rx, tx, tx_p)
                    if p_rx >= (noise_w + candidate_interf) * snr_th and p_rx >= rx_lock_th:
                        nv_2.rx_lock[e, rx] = wp.int8(tx)
                        nv_2.rx_lock_direct_ack[e, rx] = wp.uint8(0)
                        nv_2.rx_corrupt[e, rx] = wp.uint8(0)
                        nv_2.rx_sig[e, rx] = p_rx
                        nv_2.rx_interf[e, rx] = candidate_interf
                        if dims.overlap_weighted_sinr_optin != 0:
                            nv_2.rx_lock_dur_us[e,rx] = dur
                            nv_2.rx_interf_last_us[e,rx] = nv_1.now[e]
                            nv_2.rx_interf_energy[e,rx] = 0.0
                            nv_2.rx_sig_energy[e,rx] = 0.0
                # Compute maximal concurrent interference for the *currently*
                # locked sender. This remains the only effect in default mode.
                interf = _sum_interf_v67(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.now,nv_1.radio_alive,nv_2.rx_lock_direct_ack,nv_2.state, dims, e, rx, int(nv_2.rx_lock[e, rx]), tx_p)
                if interf > nv_2.rx_interf[e, rx]:
                    nv_2.rx_interf[e, rx] = interf
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(nv_0.direct_ack_end,nv_0.direct_ack_power_v392,nv_0.dsdv_purge_due,nv_0.frame_tx_power,nv_0.gain,nv_1.now,nv_1.radio_alive,nv_2.rx_interf_inst,nv_2.rx_lock,nv_2.rx_lock_direct_ack,nv_2.state,dims,e,tx_p)

