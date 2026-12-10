"""v6.7/v7.1 Parameterized Warp MAC Device Functions (Zero-Copy FIFO, Data-Mule, UavNetSim PHY)."""
from __future__ import annotations
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383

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

    @wp.func
    def _rand_slot_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, retries: int
    ) -> int:
        state = mac_next_state_v251(s.rng[e, r])
        s.rng[e, r] = state
        ret_clamped = wp.clamp(retries, 0, dims.max_retx)
        cw = wp.min(1023, ((dims.cw_min + 1) << ret_clamped) - 1)
        span = (cw + 1) if dims.cw_inclusive_upper != 0 else wp.max(1, cw)
        return int(mac_draw_v251(state) % wp.uint32(span))

    @wp.func
    def _channel_next_v323(hello_rng: wp.array2d(dtype=wp.uint64), n_radio: int, mode: int, e: int, node: int) -> int:
        """Original choices from allocation/channel_assignment.py; deterministic GPU RNG.

        Source uses Python random.Random(seed+node+66). Warp uses separately
        seeded SplitMix64: same alternatives/probability, not identical MT draws.
        """
        if mode == 0:
            return 1
        state = mac_next_state_v251(hello_rng[e,node+n_radio])
        hello_rng[e,node+n_radio] = state
        index = int(mac_draw_v251(state) % wp.uint32(3))
        return SOURCE_CH_0 if index == 0 else (SOURCE_CH_1 if index == 1 else SOURCE_CH_2)

    @wp.func
    def _channel_overlaps_v323(mode: int, wanted: int, other: int) -> int:
        # Source Channel._channel_overlaps(): abs(channelA-channelB)<5.
        return 1 if mode == 0 or wp.abs(wanted - other) < SOURCE_CHANNEL_OVERLAP_LIMIT else 0

    @wp.func
    def _qpush_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int,
        ptype: int, pid: int, src: int, dst: int, seq: int, exp: int,
        vis: wp.uint32, hops: int, ent: int,
    ) -> int:
        cnt = int(s.q_count[e, r])
        if cnt >= dims.q_cap:
            wp.atomic_add(s.stats_drop, e, 1)
            return -1
        phys = int(-1)
        for p in range(dims.q_cap):
            if s.q_used[e, r, p] == wp.uint8(0):
                phys = p
                break
        if phys < 0:
            wp.atomic_add(s.stats_drop, e, 1)
            return -1
        s.q_used[e, r, phys] = wp.uint8(1)
        s.q_order[e, r, cnt] = wp.uint8(phys)
        s.q_count[e, r] = wp.uint8(cnt + 1)
        s.q_type[e, r, phys] = wp.uint8(ptype)
        # Source Packet gets a channel on generation, relayed shallow-copy
        # preserves its old channel. A relay caller overrides below.
        s.q_expiry[e,r,phys + 2*dims.q_cap] = wp.int32(_channel_next_v323(s.hello_rng, dims.n_radio, dims.source_multichannel,e,r) if (r == src) else 1)
        s.q_pid[e, r, phys] = pid
        s.q_src[e, r, phys] = wp.int8(src)
        s.q_dst[e, r, phys] = wp.int8(dst)
        s.q_seq[e, r, phys] = seq
        # Single per-radio admission sequence shared with DSDV control FIFO.
        s.q_arrival[e, r, phys] = s.tx_arrival_next[e, r]
        s.tx_arrival_next[e, r] += 1
        s.q_expiry[e, r, phys] = exp
        s.q_expiry[e, r, phys + dims.q_cap] = 0  # 0=tx queue, not DSDV waiting list
        s.q_visited[e, r, phys] = vis
        s.q_hops[e, r, phys] = wp.uint8(hops)
        # Original UavNetSim Packet.increase_ttl() counts MAC TX attempts,
        # not just successful relay hops. Separate from custom loop-free q_hops.
        s.q_upstream_ttl[e, r, phys] = wp.uint16(0)
        s.q_entries[e, r, phys] = wp.uint8(ent)
        return phys

    @wp.func
    def _qpop_pos_v67(s: NetworkBuffersV67, e: int, r: int, pos: int):
        cnt = int(s.q_count[e, r])
        if pos < 0 or pos >= cnt:
            return
        phys = int(s.q_order[e, r, pos])
        s.q_used[e, r, phys] = wp.uint8(0)
        for i in range(pos, cnt - 1):
            s.q_order[e, r, i] = s.q_order[e, r, i + 1]
        s.q_count[e, r] = wp.uint8(cnt - 1)

    @wp.func
    def _promote_pos_v67(s: NetworkBuffersV67, e: int, r: int, pos: int):
        if pos <= 0:
            return
        phys = s.q_order[e, r, pos]
        for i in range(pos, 0, -1):
            s.q_order[e, r, i] = s.q_order[e, r, i - 1]
        s.q_order[e, r, 0] = phys

    @wp.func
    def _v337_main_tx_w(s: NetworkBuffersV67, dims: SimDimsV67,
                        e: int, tx: int, base_w: float) -> float:
        # A source route (mode 2) always snapshots active HELLO/DATA/ACK
        # power at TX start, even when only DATA power is controlled or
        # ACK uses a fixed value different from the baseline.  Preserve
        # legacy no-power-control fallback for mode-0/1 experiments.
        return (s.frame_tx_power[e, tx]
                if (dims.route_mode == 2 or dims.hello_power_control != 0
                    or dims.data_power_control != 0) else base_w)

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
    def _source_overlap_energy_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, until_us: int, tx_p: float,
    ):
        """Pinned UavNetSim Channel._evaluate(): integrate every overlapping frame.

        Original source resolves every receiver-target frame independently at
        its end, and even decodes a stronger late arrival under weaker earlier
        traffic. A single rx_lock makes that impossible. This forward-only
        event integration needs only existing rx_interf_energy array storage.
        Includes already-completed interferers, via accumulated power*time.
        V323: every source frame retains a physical channel and independently
        overlaps only transmissions with |channel-target-channel| < 5.
        Up to 8 independent source direct PHY ACK sidecars per transmitter
        are stored in existing Warp descriptor arrays (NOT 8 new descriptors).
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
        for rx in range(n):
            if s.radio_alive[e,rx] == wp.uint8(0):
                continue
            p_ch1=float(0.0)
            p_ch6=float(0.0)
            p_ch11=float(0.0)
            for other in range(n):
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
                        ch_index=other+(3 if k==0 else 4+k)*n
                        ch=int(s.dsdv_purge_due[e,ch_index])
                        if ch == SOURCE_CH_0:
                            p_ch1+=rx_ack
                        elif ch == SOURCE_CH_1:
                            p_ch6+=rx_ack
                        elif ch == SOURCE_CH_2:
                            p_ch11+=rx_ack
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
    def _source_frame_sinr_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int,
        tx: int, rx: int, kind: int, duration: int, noise_w: float,
    ) -> float:
        base = dims.n_radio
        if kind <= 1:
            idx = base + (2*tx+kind)*dims.n_radio + rx
        else:
            idx = base + 2*dims.n_radio*dims.n_radio + ((kind-2)*dims.n_radio+tx)*dims.n_radio + rx
        duration_f = float(wp.max(1, duration))
        effective_interference = s.rx_interf_energy[e,idx] / duration_f
        desired_w = (_v337_main_tx_w(s,dims,e,tx,s.tx_power_current[e])
                     if kind == 0 else ack_tx_w_v383(dims,s.tx_power_current[e]))
        desired = desired_w * s.gain[e,tx,rx]
        return desired / (noise_w + effective_interference)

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
    def _dedup_seen_v67(
        seq_arr: wp.array4d(dtype=wp.int32), ptr_arr: wp.array3d(dtype=wp.uint8),
        e: int, rx: int, src: int, seq: int,
    ) -> int:
        for k in range(16):
            if seq_arr[e, rx, src, k] == seq:
                return 1
        ptr = int(ptr_arr[e, rx, src])
        seq_arr[e, rx, src, ptr] = seq
        ptr_arr[e, rx, src] = wp.uint8((ptr + 1) & 15)
        return 0

    @wp.func
    def _v329_exact_delivered(s: NetworkBuffersV67, e: int, rx: int, src: int, seq: int) -> int:
        # Source metric uses an unbounded set of DATA IDs. For our finite
        # 1200-step episode, a bitmap is exact and never silently evicts.
        # Unsupported ids fail closed rather than falsely counting a repeat.
        if seq < 1 or seq > V329_DELIVERED_WORDS * 32:
            s.overflow[e] = wp.uint8(1)
            return 1
        index = seq - 1
        word = index // 32
        bit = wp.uint32(1) << wp.uint32(index % 32)
        old = s.dsdv_delivered_bitmap[e, rx, src, word]
        if old & bit != wp.uint32(0):
            return 1
        s.dsdv_delivered_bitmap[e, rx, src, word] = old | bit
        return 0

    @wp.func
    def _source_attempt_bucket_v318(
        s: NetworkBuffersV67, e: int, radio: int, origin: int, seq: int, now_us: int,
    ) -> int:
        """Collision-resolving fixed-capacity map for UavNetSim Packet attempt dictionary.

        Linear probing must locate an existing live key *past expired tombstones*
        before reusing any expired slot. A genuinely empty slot terminates search.
        Returning -1 fails closed only if all slots are live, not on a hash clash.
        """
        first_reusable = int(-1)
        for probe in range(SOURCE_ATTEMPT_CAP):
            idx = (seq + probe) % SOURCE_ATTEMPT_CAP
            key = int(s.source_attempt_key[e, radio, origin, idx])
            until = s.source_attempt_expiry[e, radio, origin, idx]
            if key == seq and until > now_us:
                return idx
            if key == 0:
                return first_reusable if first_reusable >= 0 else idx
            if until <= now_us and first_reusable < 0:
                first_reusable = idx
        return first_reusable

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
        # Snapshot broadcast telemetry when the frame actually starts.
        # The active frame keeps these bytes even if flight advances next tick.
        if nh < 0 and is_ack == 0 and (dims.enable_peer_telemetry != 0 or dims.route_mode == 1):
            s.hello_active_at_us[e, tx] = s.now[e]
            if dims.neighbor82_v377 != 0:
                # 2B sequence field in *this transmitted* control header;
                # receiver must NOT read the sender's live route_seq value.
                s.hello_dv_seq[e, tx, tx] = s.route_seq[e,tx,tx]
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

    @wp.func
    def _handle_hello_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
        if dims.neighbor82_v377 != 0:
            # Neighbor validity gates BOTH the route and its telemetry snapshot.
            _v312_handle_hello(s,dims,e,rx,tx)
            return
        if dims.route_mode != 0:
            # Source DSDV route processing and the project-specific 20B pose
            # extension must BOTH commit after the SAME successful RF decode.
            # DSDV-only HELLO routing previously returned before updating
            # the receiver-local actor cache (a real V313 regression).
            if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0:
                s.hello_rx_at_us[e, rx, tx] = s.hello_active_at_us[e, tx]
                for k in range(4):
                    s.hello_rx_pose[e, rx, tx, k] = s.hello_active_pose[e, tx, k]
            _v312_handle_hello(s, dims, e, rx, tx)
            return
        exp = s.now[e] + ROUTE_TTL_US
        # Receiver sees only telemetry decoded in this successful RF HELLO.
        # Do not read global peer truth from position buffers.
        if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0:
            s.hello_rx_at_us[e, rx, tx] = s.hello_active_at_us[e, tx]
            for k in range(4):
                s.hello_rx_pose[e, rx, tx, k] = s.hello_active_pose[e, tx, k]
        s.route_hop[e, rx, tx] = wp.int8(tx)
        s.route_dist[e, rx, tx] = wp.int8(1)
        s.route_mask[e, rx, tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
        s.route_expiry[e, rx, tx] = exp
        for dst in range(dims.n_radio):
            if dst == rx or dst == tx:
                continue
            if int(s.hello_dv_hop[e, tx, dst]) < 0:
                if int(s.route_hop[e, rx, dst]) == tx:
                    s.route_hop[e, rx, dst] = wp.int8(-1)
                    s.route_expiry[e, rx, dst] = 0
                continue
            pm = s.hello_dv_mask[e, tx, dst]
            if (pm & (wp.uint32(1) << wp.uint32(rx))) != wp.uint32(0):
                if int(s.route_hop[e, rx, dst]) == tx:
                    s.route_hop[e, rx, dst] = wp.int8(-1)
                    s.route_expiry[e, rx, dst] = 0
                continue
            ch = int(s.hello_dv_dist[e, tx, dst]) + 1
            if ch > dims.max_hops:
                # A current next-hop must revoke its now overlong path.
                # Keeping it until the old expiry would route into a dead end.
                if int(s.route_hop[e, rx, dst]) == tx:
                    s.route_hop[e, rx, dst] = wp.int8(-1)
                    s.route_expiry[e, rx, dst] = 0
                continue
            rh = int(s.route_hop[e, rx, dst])
            if rh < 0 or s.route_expiry[e, rx, dst] <= s.now[e] or ch < int(s.route_dist[e, rx, dst]) or rh == tx:
                s.route_hop[e, rx, dst] = wp.int8(tx)
                s.route_dist[e, rx, dst] = wp.int8(ch)
                s.route_mask[e, rx, dst] = (pm | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all
                s.route_expiry[e, rx, dst] = exp

    @wp.func
    def _deliver_data_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx_node: int, slot: int, src: int, seq: int):
        if dims.enable_pdr_audit != 0 and rx == dims.gcs_id and 0 <= src and src < dims.n_uav:
            if dims.route_mode == 2:
                pdr_receive_source_v329(s, e, src, seq, s.q_expiry[e, tx_node, slot])
            else:
                pdr_receive_v251(s, e, src, seq, s.q_expiry[e, tx_node, slot])
        is_dup = (_v329_exact_delivered(s, e, rx, src, seq) if dims.route_mode == 2
                  else _dedup_seen_v67(s.delivered_seq, s.delivered_ptr, e, rx, src, seq))
        if is_dup == 0:
            # Pinned Metrics.datapacket_arrived is destination-independent;
            # count any unique DATA delivery in an explicit source traffic run.
            if s.source_bench_enabled[e] != wp.uint8(0) and dims.route_mode == 2:
                wp.atomic_add(s.source_bench_delivered, e, 1)
            if rx == dims.gcs_id:
                wp.atomic_add(s.stats_gcs, e, 1)
                if dims.route_mode != 0:
                    # Each unique GCS arrival: use the packet's original birth
                    # time from immutable TTL. The source UavNetSim metrics
                    # records received creation_time and packet_length (bits).
                    expiry = s.q_expiry[e, tx_node, slot]
                    age = wp.max(0, s.now[e] - (expiry - PKT_TTL_US))
                    bits = dims.data_header_us * 2 + 64 * int(s.q_entries[e, tx_node, slot])
                    wp.atomic_add(s.stats_gcs_delivery_delay_us_v312, e, wp.int64(age))
                    wp.atomic_add(s.stats_gcs_delivery_bits_v312, e, wp.int64(bits))
                    # UavNetSim Metrics.average_hops uses Packet.get_current_ttl():
                    # MAC retries count too, unlike pure relay-hop metrics.
                    wp.atomic_add(s.stats_gcs_hops_v312, e, wp.int64(int(s.q_upstream_ttl[e, tx_node, slot])))
            else:
                wp.atomic_add(s.stats_peer, e, 1)
            # The caller saved tx_node before clearing rx_lock; never index with -1.
            ent = int(s.q_entries[e, tx_node, slot])
            rx_now_s = float(wp.max(0, s.now[e] - s.mission_epoch_us[e])) * 1.0e-6
            for k in range(dims.k_entries):
                if k >= ent:
                    break
                w0 = s.q_word0[e, tx_node, slot, k]
                w1 = s.q_word1[e, tx_node, slot, k]
                if dims.scalable_wire == 0:
                    org = int(w0 & wp.uint32(0x7))
                    cid = int((w0 >> wp.uint32(3)) & wp.uint32(0x1FF))
                    gen = int((w0 >> wp.uint32(12)) & wp.uint32(0xFFFFF))
                else:
                    org = int(w0 & wp.uint32(0x1F))
                    cid = int((w0 >> wp.uint32(5)) & wp.uint32(0xFFF))
                    gen = int((w0 >> wp.uint32(17)) & wp.uint32(0x7FFF))
                np_v = wp.uint16(w1 & wp.uint32(0xFFFF))
                nn_v = wp.uint16((w1 >> wp.uint32(16)) & wp.uint32(0xFFFF))
                if org >= dims.n_uav or cid >= dims.num_cells:
                    continue
                if gen > 32767:
                    gen = 32767
                old_g = int(s.ledger_gen[e, rx, org, cid])
                old_pos = int(s.ledger_pos[e, rx, org, cid])
                old_neg = int(s.ledger_neg[e, rx, org, cid])
                new_info = int(0)
                if dims.aoi_ewma != 0:
                    if gen > old_g:
                        new_info = 1
                        s.ledger_pos[e, rx, org, cid] = np_v
                        s.ledger_neg[e, rx, org, cid] = nn_v
                        s.ledger_gen[e, rx, org, cid] = wp.int16(gen)
                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
                else:
                    if np_v > s.ledger_pos[e, rx, org, cid] or nn_v > s.ledger_neg[e, rx, org, cid]:
                        new_info = 1
                    if np_v > s.ledger_pos[e, rx, org, cid]:
                        s.ledger_pos[e, rx, org, cid] = np_v
                    if nn_v > s.ledger_neg[e, rx, org, cid]:
                        s.ledger_neg[e, rx, org, cid] = nn_v
                    if gen > old_g:
                        s.ledger_gen[e, rx, org, cid] = wp.int16(gen)
                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
                # V364: under Zhang MAX Eq.(16), receiving a new per-origin
                # observation which does NOT exceed the previously held MAX
                # for this receiver/cell must NOT create information reward.
                # (E.g. GCS has origin0 pos=3, then origin1 pos=1.)
                # Only inspect O(n_uav) other origin entries for *accepted*
                # snapshots with increased original sensor counts. Keep three
                # metrics separate: raw packets, newly accepted DS entries,
                # and the number of actual increments in MAX counts.
                if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
                    if rx == dims.gcs_id:
                        wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                    else:
                        wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
                    prev_pmax = old_pos
                    prev_nmax = old_neg
                    for other in range(dims.n_uav):
                        if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
                            prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
                            prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
                    # V364: reward the actual increase in Zhang's cumulative
                    # MAX N+ and N-, NOT a fixed bonus per new packet/entry.
                    # Sending counts 1,2,3 in 3 packets and sending 3 once
                    # must produce exactly the same cumulative bonus.
                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
                    gain_counts = gain_pos + gain_neg
                    if gain_counts > 0:
                        if rx == dims.gcs_id:
                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
                        else:
                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
                if rx == dims.gcs_id:
                    latest = int(s.gcs_latest[e, cid])
                    # Keep generation and receive time paired for the freshest
                    # cell sample. Another origin's older, novel evidence can
                    # improve DS belief without refreshing this AoI pair.
                    if gen > latest or (gen == latest and new_info != 0):
                        s.gcs_latest[e, cid] = wp.int16(gen)
                        s.gcs_last_rx_us[e, cid] = s.now[e]
        if s.source_bench_enabled[e] == wp.uint8(0):
            # Pinned UavNetSim only sends a hop-level AckPacket, handled
            # separately by _v324_enqueue_source_phy_ack. It does NOT send
            # the project's additional DS end-to-end application ACK.
            pid = s.next_pid[e]
            s.next_pid[e] = pid + 1
            _qpush_v67(s, dims, e, rx, PKT_E2E_ACK, pid, rx, src, seq, s.now[e] + PKT_TTL_US, wp.uint32(1) << wp.uint32(rx), 0, 0)

    @wp.func
    def _deliver_e2e_ack_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, src: int, seq: int):
        # Project-only application ACK (not the source UavNetSim hop AckPacket).
        # V326: Do not count or remember an unowned/wrong-destination/late ACK.
        # Previously stats_e2e was incremented BEFORE checking pending, so a
        # stray ACK could make delivery metrics claim success without a DATA
        # snapshot. Source DSDV hop ACK does not authorize DS watermark updates.
        if rx < 0 or rx >= dims.n_uav or src < 0 or src >= dims.n_radio:
            return
        for p in range(dims.p_cap):
            if (s.pending_valid[e, rx, p] != wp.uint8(0)
                    and s.pending_expiry[e, rx, p] > s.now[e]
                    and s.pending_seq[e, rx, p] == seq
                    and int(s.pending_dst[e, rx, p]) == src):
                if _dedup_seen_v67(s.delivered_ack_seq, s.delivered_ack_ptr, e, rx, src, seq) != 0:
                    return
                wp.atomic_add(s.stats_e2e, e, 1)
                # The E2E ACK source must be the DATA's intended destination;
                # sequence numbers alone are insufficient across destinations.
                dst = int(s.pending_dst[e, rx, p])
                ent = int(s.pending_entries[e, rx, p])
                for k in range(dims.k_entries):
                    if k >= ent:
                        break
                    w0 = s.pending_word0[e, rx, p, k]
                    if dims.scalable_wire == 0:
                        org = int(w0 & wp.uint32(0x7))
                        cid = int((w0 >> wp.uint32(3)) & wp.uint32(0x1FF))
                        gen = int((w0 >> wp.uint32(12)) & wp.uint32(0xFFFFF))
                    else:
                        org = int(w0 & wp.uint32(0x1F))
                        cid = int((w0 >> wp.uint32(5)) & wp.uint32(0xFFF))
                        gen = int((w0 >> wp.uint32(17)) & wp.uint32(0x7FFF))
                    if org >= dims.n_uav or cid >= dims.num_cells:
                        continue
                    if gen > 32767:
                        gen = 32767
                    idx = org * dims.num_cells + cid
                    if gen > int(s.ack_origin_gen[e, rx, dst, idx]):
                        s.ack_origin_gen[e, rx, dst, idx] = wp.int16(gen)
                s.pending_valid[e, rx, p] = wp.uint8(0)
                break
