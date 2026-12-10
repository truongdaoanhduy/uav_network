"""v6.7/v7.1 Parameterized Warp MAC Device Functions (Zero-Copy FIFO, Data-Mule, UavNetSim PHY)."""
from __future__ import annotations
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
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

if HAS_WARP:
    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251
    from zhang_xue.gpu.kernels.routing_v312 import _v312_handle_hello

    from .mac_storage_v383 import (_rand_slot_v67, _channel_next_v323, _channel_overlaps_v323, _qpush_v67, _qpop_pos_v67, _promote_pos_v67, _dedup_seen_v67, _v329_exact_delivered, _source_attempt_bucket_v318)

    from .mac_delivery_v383 import (_handle_hello_v67, _deliver_data_v67, _deliver_e2e_ack_v67)

    @wp.func
    def _sum_interf_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
    ) -> float:
        tot = float(0.0)
        for o in range(dims.n_radio):
            if o == rx or s.radio_alive[e, o] == wp.uint8(0):
                continue
            st = int(s.state[e, o])
            main_active = st == ST_TX or st == ST_TX_ACK
            # Original PHY frames (including multiple independent ACK sidecars)
            # contribute their own received power when their channels overlap.
            if main_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl + 2*dims.n_radio]),int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
                tot += _v337_main_tx_w(s, dims, e, o, tx_p) * s.gain[e, o, rx]
            ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
            for ack_k in range(ack_cap):
                ack_idx=o+ack_k*dims.n_radio
                ack_active=s.direct_ack_end[e,ack_idx] > s.now[e] and s.direct_ack_end[e,ack_idx] != NEVER_US
                channel_idx=o+(3 if ack_k==0 else 4+ack_k)*dims.n_radio
                if ack_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl+2*dims.n_radio]),int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
                    tot += ack_tx_w_v383(dims,tx_p) * s.gain[e,o,rx]
        return tot

    @wp.func
    def _flush_rx_interf_v307(s: NetworkBuffersV67, e: int, rx: int, t: int):
        # Integrate over the prior constant-active-transmitter segment.
        dt = t - s.rx_interf_last_us[e, rx]
        if dt > 0:
            fdt = float(dt)
            s.rx_interf_energy[e, rx] = s.rx_interf_energy[e, rx] + s.rx_interf_inst[e, rx] * fdt
            s.rx_sig_energy[e, rx] = s.rx_sig_energy[e, rx] + s.rx_sig[e, rx] * fdt
            s.rx_interf_last_us[e, rx] = t

    @wp.func
    def _refresh_interf_v307(s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx_p: float):
        for rx in range(dims.n_radio):
            locked_tx = int(s.rx_lock[e,rx])
            if locked_tx >= 0:
                s.rx_interf_inst[e,rx] = _sum_interf_v67(s,dims,e,rx,locked_tx,tx_p)

    @wp.func
    def _busy_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, tx_p: float, cca_th: float,
    ) -> int:
        if int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK:
            return 1
        tot = float(0.0)
        wanted = int(1)
        if dims.source_multichannel != 0:
            if (dims.route_mode == 2 and int(s.retries[e,r]) == 0 and
                    (s.hello_pending[e,r] != wp.uint8(0) or int(s.q_count[e,r]) > 0)):
                # V352: SOURCE DSDV uses a single ordered HELLO/DATA FIFO.
                # CCA must sense the CHANNEL of the frame actually selected
                # later in events_v67, not automatically the pending HELLO's
                # channel. An older routable DATA/E2E-ACK can go first.
                selected = int(-1)
                for p in range(int(s.q_count[e,r])):
                    phys = int(s.q_order[e,r,p])
                    if s.q_used[e,r,phys] == wp.uint8(0):
                        continue
                    # _select_routable_slot_v67 removes expired TX packets,
                    # skips DSDV waiting-list packets, prioritizes E2E ACK.
                    waiting = s.q_expiry[e,r,phys + dims.q_cap]
                    expiry = s.q_expiry[e,r,phys]
                    if waiting != 0 or expiry <= s.now[e]:
                        continue
                    dst = int(s.q_dst[e,r,phys])
                    if dst < 0 or dst >= dims.n_radio:
                        continue
                    if (int(s.route_hop[e,r,dst]) < 0 or
                            s.route_expiry[e,r,dst] <= s.now[e]):
                        continue
                    if int(s.q_type[e,r,phys]) == PKT_E2E_ACK:
                        selected = phys
                        break
                    if selected < 0:
                        selected = phys
                if s.hello_pending[e,r] != wp.uint8(0):
                    head = int(s.dsdv_ctrl_head[e,r])
                    ctrl_channel = int(s.dsdv_ctrl_ids[e,r,head + DSDV_CTRL_CAP])
                    if (selected >= 0 and
                            s.dsdv_ctrl_arrival[e,r,head] >= s.q_arrival[e,r,selected]):
                        wanted = int(s.q_expiry[e,r,selected + 2*dims.q_cap])
                    else:
                        wanted = ctrl_channel
                elif selected >= 0:
                    # G05: No HELLO pending is NOT equivalent to choosing
                    # q_order[0]. E2E ACK has priority and DSDV waiting-list
                    # slots are not ready. CCA must sense the eligible MAC
                    # packet's channel, mirroring _select_routable_slot_v67.
                    wanted = int(s.q_expiry[e,r,selected + 2*dims.q_cap])
            elif s.hello_pending[e,r] != wp.uint8(0) and int(s.retries[e,r]) == 0:
                wanted = int(s.dsdv_ctrl_ids[e,r,int(s.dsdv_ctrl_head[e,r]) + DSDV_CTRL_CAP])
            elif int(s.active_slot[e,r]) >= 0:
                wanted = int(s.q_expiry[e,r,int(s.active_slot[e,r]) + 2*dims.q_cap])
            elif int(s.q_count[e,r]) > 0:
                wanted = int(s.q_expiry[e,r,int(s.q_order[e,r,0]) + 2*dims.q_cap])
        for o in range(dims.n_radio):
            if o != r and s.radio_alive[e, o] != wp.uint8(0):
                st = int(s.state[e, o])
                if (st == ST_TX or st == ST_TX_ACK) and _channel_overlaps_v323(dims.source_multichannel,wanted,int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0:
                    tot += _v337_main_tx_w(s,dims,e,o,tx_p) * s.gain[e, o, r]
                # Original UavNetSim Channel.is_busy_for sees network-layer
                # ACK direct Phy transmissions independently from MAC DATA.
                ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
                for ack_slot in range(ack_cap):
                    ack_idx=o+ack_slot*dims.n_radio
                    ch_idx=o+(3 if ack_slot==0 else 4+ack_slot)*dims.n_radio
                    if s.direct_ack_end[e,ack_idx] > s.now[e] and s.direct_ack_end[e,ack_idx] != NEVER_US and _channel_overlaps_v323(dims.source_multichannel,wanted,int(s.dsdv_purge_due[e,ch_idx])) != 0:
                        tot += ack_tx_w_v383(dims,tx_p)*s.gain[e,o,r]
        return 1 if tot >= cca_th else 0

    @wp.func
    def _start_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int, dur: int,
        nh: int, is_ack: int, pid: int, tx_p: float, cca_th: float, noise_w: float, snr_th: float,
        ready_mask: wp.uint32,
    ):
        s.tx_power_current[e] = tx_p
        if dims.overlap_weighted_sinr_optin != 0:
            # Flush ongoing locks before changing active transmitters.
            for rx in range(dims.n_radio):
                if int(s.rx_lock[e, rx]) >= 0:
                    _flush_rx_interf_v307(s,e,rx,s.now[e])
        if dims.route_mode == 2:
            for rx in range(dims.n_radio):
                # All receiver-target overlaps are stored independent of any
                # other already-active frame, matching original Channel().
                idx = dims.n_radio + 2 * tx * dims.n_radio + rx
                s.rx_interf_energy[e, idx] = 0.0
                s.rx_rf_exposure_v383[e, idx] = 0.0
        # Snapshot broadcast telemetry when the frame actually starts.
        # The active frame keeps these bytes even if flight advances next tick.
        if nh < 0 and is_ack == 0 and (dims.enable_peer_telemetry != 0 or dims.route_mode == 1):
            s.hello_active_at_us[e, tx] = s.now[e]
            if dims.route_mode == 1:
                for k in range(3):
                    s.hello_active_xyz[e, tx, k] = s.route_xyz[e, tx, k]
            for k in range(4):
                s.hello_active_pose[e, tx, k] = s.hello_offer_pose[e, tx, k]
        # Source: mac/csma_ca.py calls pkd.increase_ttl() immediately
        # before every unicast DATA attempt, including retransmissions.
        if dims.route_mode != 0 and nh >= 0 and is_ack == 0:
            slot = int(s.active_slot[e, tx])
            if slot >= 0 and int(s.q_type[e, tx, slot]) == PKT_DATA:
                s.q_upstream_ttl[e, tx, slot] = wp.uint16(
                    wp.min(65535, int(s.q_upstream_ttl[e, tx, slot]) + 1)
                )
                if dims.route_mode == 2:
                    org = int(s.q_src[e,tx,slot])
                    seq = int(s.q_seq[e,tx,slot])
                    if 0 <= org and org < dims.n_uav and seq > 0:
                        bucket = _source_attempt_bucket_v318(s, e, tx, org, seq, s.now[e])
                        if bucket < 0:
                            # All slots occupied by other live packets. Never
                            # overwrite a retransmission counter; fail closed.
                            s.overflow[e] = wp.uint8(1)
                            return
                        key = s.source_attempt_key[e,tx,org,bucket]
                        if key != seq or s.source_attempt_expiry[e,tx,org,bucket] <= s.now[e]:
                            s.source_attempt_count[e,tx,org,bucket] = wp.uint8(0)
                        s.source_attempt_key[e,tx,org,bucket] = seq
                        s.source_attempt_expiry[e,tx,org,bucket] = s.q_expiry[e,tx,slot]
                        s.source_attempt_count[e,tx,org,bucket] = wp.uint8(
                            wp.min(255,int(s.source_attempt_count[e,tx,org,bucket])+1)
                        )
        # Half-duplex: starting TX corrupts any frame currently locked on this radio.
        if int(s.rx_lock[e, tx]) >= 0:
            s.rx_corrupt[e, tx] = wp.uint8(1)
        if is_ack == 1:
            s.dsdv_purge_due[e,tx + 2*dims.n_radio] = s.dsdv_purge_due[e,tx + 4*dims.n_radio]
        elif nh >= 0:
            slot_ch = int(s.active_slot[e,tx])
            if slot_ch >= 0:
                s.dsdv_purge_due[e,tx + 2*dims.n_radio] = s.q_expiry[e,tx,slot_ch + 2*dims.q_cap]
        # V373: each transmitted ACK uses the explicit ACK RF setting.
        # Queued E2E ACK and legacy MAC ACK are on the main channel.
        # Direct ACK sidecars use the same power in source-specific PHY paths.
        active_power=tx_p
        if is_ack == 1:
            active_power=ack_tx_w_v383(dims,tx_p)
        if dims.hello_power_control != 0 and nh < 0 and is_ack == 0:
            active_power=s.hello_power_setting[e,tx]
        elif nh >= 0 and is_ack == 0:
            active_slot=int(s.active_slot[e,tx])
            if active_slot>=0 and int(s.q_type[e,tx,active_slot])==PKT_E2E_ACK:
                active_power=ack_tx_w_v383(dims,tx_p)
            elif dims.data_power_control != 0 and active_slot>=0 and int(s.q_type[e,tx,active_slot])==PKT_DATA:
                # Retransmissions snapshot the DATA setting at each TX start.
                active_power=s.data_power_setting[e,tx]
        s.frame_tx_power[e,tx]=active_power
        # HELLO tx_channel populated from control FIFO before _start.
        s.state[e, tx] = wp.int8(ST_TX_ACK if is_ack == 1 else ST_TX)
        s.deadline[e, tx] = s.now[e] + dur
        s.next_hop[e, tx] = wp.int8(nh)
        s.tx_pkt_id[e, tx] = pid
        rx_lock_th = cca_th if dims.rx_lock_on_cca != 0 else (noise_w * snr_th)
        for rx in range(dims.n_radio):
            if rx == tx or s.radio_alive[e, rx] == wp.uint8(0):
                continue
            p_rx = active_power * s.gain[e, tx, rx]
            # All contenders were selected from the same pre-start channel.
            # A same-slot contender cannot hear a frame that starts with it.
            same_slot = (ready_mask & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0)
            if not same_slot and _busy_v67(s, dims, e, rx, tx_p, cca_th) != 0:
                rst = int(s.state[e, rx])
                if dims.route_mode == 2 and is_ack == 0 and (rst == ST_DIFS or rst == ST_BACKOFF):
                    # UavNetSim CsmaCa.listen polls every 1us. For DATA/HELLO
                    # the SimPy resource-grant at the same timestamp occurs
                    # after an already-scheduled listener probe; the first
                    # observable busy probe is the next 1us tick.
                    due = s.now[e] + 1
                    if due < s.source_listen_poll_due[e,rx]:
                        s.source_listen_poll_due[e,rx] = due
                elif rst == ST_DIFS:
                    s.state[e, rx] = wp.int8(ST_IDLE)
                    s.deadline[e, rx] = NEVER_US
                elif rst == ST_BACKOFF:
                    rem = s.deadline[e, rx] - s.now[e]
                    s.backoff_rem[e, rx] = rem if rem > 0 else 0
                    s.frozen[e, rx] = wp.uint8(1)
                    s.state[e, rx] = wp.int8(ST_IDLE)
                    s.deadline[e, rx] = NEVER_US
            if dims.route_mode == 2:
                # Original SimPy evaluates EACH overlapping PHY target at its
                # own end; a single receiver lock would lose late strong DATA.
                continue
            if int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK:
                continue
            if int(s.rx_lock[e, rx]) < 0:
                if p_rx >= rx_lock_th:
                    s.rx_lock[e, rx] = wp.int8(tx)
                    s.rx_lock_direct_ack[e, rx] = wp.uint8(0)
                    s.rx_corrupt[e, rx] = wp.uint8(0)
                    s.rx_sig[e, rx] = p_rx
                    s.rx_interf[e, rx] = _sum_interf_v67(s, dims, e, rx, tx, tx_p)
                    if dims.overlap_weighted_sinr_optin != 0:
                        s.rx_lock_dur_us[e,rx] = dur
                        s.rx_interf_last_us[e,rx] = s.now[e]
                        s.rx_interf_energy[e,rx] = 0.0
                        s.rx_sig_energy[e,rx] = 0.0
            else:
                # V165 opt-in strongest-SINR capture ONLY for simultaneous
                # preselected contenders from the same DCF slot.
                # Do NOT allow a late-arriving frame to preempt the receiver:
                # late-capture requires separately modeled preamble/SFD sync.
                # This path is unreachable at enable_strongest_capture=0:
                # the complete frozen first-acquired lock behavior is preserved.
                locked_tx = int(s.rx_lock[e, rx])
                old_same_slot = (ready_mask & (wp.uint32(1) << wp.uint32(locked_tx))) != wp.uint32(0)
                if dims.enable_strongest_capture != 0 and old_same_slot and p_rx > s.rx_sig[e, rx]:
                    candidate_interf = _sum_interf_v67(s, dims, e, rx, tx, tx_p)
                    if p_rx >= (noise_w + candidate_interf) * snr_th and p_rx >= rx_lock_th:
                        s.rx_lock[e, rx] = wp.int8(tx)
                        s.rx_lock_direct_ack[e, rx] = wp.uint8(0)
                        s.rx_corrupt[e, rx] = wp.uint8(0)
                        s.rx_sig[e, rx] = p_rx
                        s.rx_interf[e, rx] = candidate_interf
                        if dims.overlap_weighted_sinr_optin != 0:
                            s.rx_lock_dur_us[e,rx] = dur
                            s.rx_interf_last_us[e,rx] = s.now[e]
                            s.rx_interf_energy[e,rx] = 0.0
                            s.rx_sig_energy[e,rx] = 0.0
                # Compute maximal concurrent interference for the *currently*
                # locked sender. This remains the only effect in default mode.
                interf = _sum_interf_v67(s, dims, e, rx, int(s.rx_lock[e, rx]), tx_p)
                if interf > s.rx_interf[e, rx]:
                    s.rx_interf[e, rx] = interf
        if dims.overlap_weighted_sinr_optin != 0:
            _refresh_interf_v307(s,dims,e,tx_p)

