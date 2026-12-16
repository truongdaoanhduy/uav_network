"""v6.7/v7.1 Parameterized Warp MAC Device Functions (Zero-Copy FIFO, Data-Mule, UavNetSim PHY)."""
from __future__ import annotations
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
from .frame_rf_v383 import _v337_main_tx_w

from .pdr_v251 import pdr_receive_v251, pdr_receive_source_v329, _legacy_bucket_v395

from zhang_xue.gpu.state_v67 import (
    HAS_WARP,
    HELLO_V89_TX_US,
    E2E_ACK_FRAME_US,
    NEVER_US,
    PKT_DATA,
    PENDING_ACK_GRACE_V418,
    PKT_E2E_ACK,
    PKT_TTL_US,
    PDR_RING_V308, PDR_RING_MASK_V308,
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
    from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251
    from zhang_xue.gpu.kernels.routing_v312 import _v312_handle_hello

    @wp.func
    def _rand_slot_v67(
        nb_rng: wp.array2d(dtype=wp.uint64), dims: SimDimsV67, e: int, r: int, retries: int
    ) -> int:
        state = mac_next_state_v251(nb_rng[e, r])
        nb_rng[e, r] = state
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
    def _selected_cca_channel_v384(nb_active_slot: wp.array2d(dtype=wp.int16),nb_dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32),nb_dsdv_ctrl_head: wp.array2d(dtype=wp.uint8),nb_dsdv_ctrl_ids: wp.array3d(dtype=wp.int32),nb_hello_pending: wp.array2d(dtype=wp.uint8),nb_now: wp.array(dtype=wp.int32),nb_q_arrival: wp.array3d(dtype=wp.int32),nb_q_count: wp.array2d(dtype=wp.uint8),nb_q_dst: wp.array3d(dtype=wp.int8),nb_q_expiry: wp.array3d(dtype=wp.int32),nb_q_order: wp.array3d(dtype=wp.uint8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_q_used: wp.array3d(dtype=wp.uint8),nb_retries: wp.array2d(dtype=wp.uint8),nb_route_expiry: wp.array3d(dtype=wp.int32),nb_route_hop: wp.array3d(dtype=wp.int8),dims:SimDimsV67,e:int,r:int)->int:
        """Channel selected by MAC DIFS/CCA for the current half-duplex radio."""
        wanted=int(SOURCE_CH_0)
        if dims.source_multichannel==0:
            return wanted
        if (dims.route_mode==2 and int(nb_retries[e,r])==0 and
            (nb_hello_pending[e,r]!=wp.uint8(0) or int(nb_q_count[e,r])>0)):
            selected=int(-1)
            for p in range(int(nb_q_count[e,r])):
                phys=int(nb_q_order[e,r,p])
                if nb_q_used[e,r,phys]==wp.uint8(0):continue
                if nb_q_expiry[e,r,phys+dims.q_cap]!=0 or nb_q_expiry[e,r,phys]<=nb_now[e]:continue
                dst=int(nb_q_dst[e,r,phys])
                if dst<0 or dst>=dims.n_radio:continue
                if int(nb_route_hop[e,r,dst])<0 or nb_route_expiry[e,r,dst]<=nb_now[e]:continue
                if int(nb_q_type[e,r,phys])==PKT_E2E_ACK:
                    selected=phys
                    break
                if selected<0:selected=phys
            if nb_hello_pending[e,r]!=wp.uint8(0):
                head=int(nb_dsdv_ctrl_head[e,r])
                ctrl_ch=int(nb_dsdv_ctrl_ids[e,r,head+DSDV_CTRL_CAP])
                if selected>=0 and nb_dsdv_ctrl_arrival[e,r,head]>=nb_q_arrival[e,r,selected]:
                    wanted=int(nb_q_expiry[e,r,selected+2*dims.q_cap])
                else:wanted=ctrl_ch
            elif selected>=0:wanted=int(nb_q_expiry[e,r,selected+2*dims.q_cap])
        elif nb_hello_pending[e,r]!=wp.uint8(0) and int(nb_retries[e,r])==0:
            wanted=int(nb_dsdv_ctrl_ids[e,r,int(nb_dsdv_ctrl_head[e,r])+DSDV_CTRL_CAP])
        elif int(nb_active_slot[e,r])>=0:
            wanted=int(nb_q_expiry[e,r,int(nb_active_slot[e,r])+2*dims.q_cap])
        elif int(nb_q_count[e,r])>0:
            wanted=int(nb_q_expiry[e,r,int(nb_q_order[e,r,0])+2*dims.q_cap])
        return wanted

    @wp.func
    def _queued_app_ack_slot_v389(
        nb_active_slot: wp.array2d(dtype=wp.int16),
        nb_now: wp.array(dtype=wp.int32),nb_q_count: wp.array2d(dtype=wp.uint8),nb_q_dst: wp.array3d(dtype=wp.int8),nb_q_expiry: wp.array3d(dtype=wp.int32),nb_q_order: wp.array3d(dtype=wp.uint8),nb_q_seq: wp.array3d(dtype=wp.int32),nb_q_src: wp.array3d(dtype=wp.int8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_q_used: wp.array3d(dtype=wp.uint8), dims: SimDimsV67, e: int, r: int,
        src: int, dst: int, seq: int,
    ) -> int:
        if dims.coalesce_queued_app_ack_v388 != 0:
            for pos in range(int(nb_q_count[e, r])):
                slot = int(nb_q_order[e, r, pos])
                if (slot != int(nb_active_slot[e,r])
                    and nb_q_used[e, r, slot] != wp.uint8(0)
                    and int(nb_q_type[e, r, slot]) == PKT_E2E_ACK
                    and int(nb_q_src[e, r, slot]) == src
                    and int(nb_q_dst[e, r, slot]) == dst
                    and int(nb_q_seq[e, r, slot]) == seq
                    and nb_q_expiry[e, r, slot] > nb_now[e]):
                    return slot
        return -1

    @wp.func
    def _qpush_v67(
        nv_0: NV411_qpush_v67_0,nv_1: NV411_qpush_v67_1,nv_2: NV411_qpush_v67_2, dims: SimDimsV67, e: int, r: int,
        ptype: int, pid: int, src: int, dst: int, seq: int, exp: int,
        vis: wp.uint32, hops: int, ent: int,owner_pid:int=0,
    ) -> int:
        cnt = int(nv_1.q_count[e, r])
        if ptype == PKT_E2E_ACK:
            existing = _queued_app_ack_slot_v389(nv_0.active_slot,nv_0.now,nv_1.q_count,nv_1.q_dst,nv_1.q_expiry,nv_1.q_order,nv_1.q_seq,nv_1.q_src,nv_1.q_type,nv_1.q_used, dims, e, r, src, dst, seq)
            if existing >= 0:
                return existing
        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
                and (dims.neighbor82_v377 != 0 or dims.dsdv_app_ack_priority_v388 != 0)):
            # This is the project's application E2E ACK, not UavNetSim's
            # independent PHY hop AckPacket. With a full queue, sacrifice
            # the newest non-active DATA (never an in-flight MAC frame).
            # An ACK cannot guarantee delivery under full active congestion,
            # but it may not be starved behind entirely queued DATA.
            victim_pos = int(-1)
            victim_phys = int(-1)
            for p in range(cnt-1, -1, -1):
                ph = int(nv_1.q_order[e, r, p])
                # A DIFS/BACKOFF/SIFS contention has selected the *head*
                # even if active_slot is -1. Preserve its recorded packet ID
                # at any queue position as well as the historical head guard.
                protects_head=(int(nv_1.state[e,r])==ST_DIFS or
                               int(nv_1.state[e,r])==ST_BACKOFF or
                               int(nv_1.state[e,r])==ST_SIFS or
                               nv_0.frozen[e,r]!=wp.uint8(0))
                if (nv_1.q_used[e, r, ph] != wp.uint8(0)
                        and int(nv_1.q_type[e, r, ph]) == PKT_DATA
                        and ph != int(nv_0.active_slot[e, r])
                        and not (protects_head and (p==0 or
                            nv_1.q_pid[e,r,ph]==owner_pid))):
                    victim_pos = p
                    victim_phys = ph
                    break
            if victim_pos >= 0:
                # The DATA packet never reached the application ACK; clear
                # its producer-side pending snapshot or the source is blocked
                # until the 10s E2E TTL. Do not falsely mark this packet as
                # received in PDR: it remains a correctly measured loss.
                if int(nv_1.q_src[e,r,victim_phys]) == r:
                    evicted_seq=int(nv_1.q_seq[e,r,victim_phys])
                    evicted_dst=int(nv_1.q_dst[e,r,victim_phys])
                    evicted_exp=(nv_1.q_expiry[e,r,victim_phys]
                                 - nv_1.q_expiry[e,r,victim_phys+3*dims.q_cap])  # PDR identity immutable
                    never_tx=nv_1.q_upstream_ttl[e,r,victim_phys]==wp.uint16(0)
                    # Only a never-transmitted DATA can invalidate producer-side
                    # pending custody; an already-sent copy may reach the GCS.
                    if never_tx:
                        if evicted_dst==dims.gcs_id and dims.enable_pdr_audit!=0:
                            if nv_0.pdr_cohort_v308_enabled[e]!=0:
                                total=int(nv_0.pdr_offer_idx[e,r])
                                for back in range(wp.min(total,PDR_RING_V308)):
                                    bucket=(total-1-back)&PDR_RING_MASK_V308
                                    if (nv_0.pdr_seq_v308[e,r,bucket]==evicted_seq
                                            and nv_0.pdr_expiry_v308[e,r,bucket]==evicted_exp):
                                        nv_0.pdr_expiry_v308[e,r,bucket]=nv_0.now[e]
                                        break
                            else:
                                bucket=_legacy_bucket_v395(evicted_exp-PKT_TTL_US)
                                if (nv_0.pdr_seq[e,r,bucket]==evicted_seq
                                        and nv_0.pdr_expiry[e,r,bucket]==evicted_exp):
                                    nv_0.pdr_expiry[e,r,bucket]=nv_0.now[e]
                        for pend in range(dims.p_cap):
                            if (nv_0.pending_valid[e,r,pend]!=wp.uint8(0)
                                    and int(nv_0.pending_seq[e,r,pend])==evicted_seq
                                    and int(nv_0.pending_dst[e,r,pend])==evicted_dst):
                                nv_0.pending_valid[e,r,pend]=wp.uint8(0)
                                nv_0.pending_seq[e,r,pend]=0
                                nv_0.pending_expiry[e,r,pend]=0
                                nv_0.pending_entries[e,r,pend]=wp.uint8(0)
                                nv_0.pending_dst[e,r,pend]=wp.int8(-1)
                    else:
                        # Preserve bounded ACK grace for a past attempt,
                        # matching the normal drop path's 500ms contract.
                        cap=wp.min(nv_0.now[e]+500000,NEVER_US-1)
                        for pend in range(dims.p_cap):
                            if (nv_0.pending_valid[e,r,pend]!=wp.uint8(0)
                                and int(nv_0.pending_seq[e,r,pend])==evicted_seq
                                and int(nv_0.pending_dst[e,r,pend])==evicted_dst):
                                nv_0.pending_expiry[e,r,pend]=wp.min(nv_0.pending_expiry[e,r,pend],cap)
                                nv_0.pending_valid[e,r,pend]=wp.uint8(PENDING_ACK_GRACE_V418)
                nv_1.q_used[e, r, victim_phys] = wp.uint8(0)
                for p in range(victim_pos, cnt-1):
                    nv_1.q_order[e, r, p] = nv_1.q_order[e, r, p+1]
                cnt -= 1
                nv_1.q_count[e, r] = wp.uint8(cnt)
                wp.atomic_add(nv_2.stats_drop, e, 1)  # real DATA eviction
        if cnt >= dims.q_cap:
            wp.atomic_add(nv_2.stats_drop, e, 1)
            return -1
        phys = int(-1)
        for p in range(dims.q_cap):
            if nv_1.q_used[e, r, p] == wp.uint8(0):
                phys = p
                break
        if phys < 0:
            wp.atomic_add(nv_2.stats_drop, e, 1)
            return -1
        nv_1.q_used[e, r, phys] = wp.uint8(1)
        nv_1.q_order[e, r, cnt] = wp.uint8(phys)
        nv_1.q_count[e, r] = wp.uint8(cnt + 1)
        nv_1.q_type[e, r, phys] = wp.uint8(ptype)
        # Source Packet gets a channel on generation, relayed shallow-copy
        # preserves its old channel. A relay caller overrides below.
        nv_1.q_expiry[e,r,phys + 2*dims.q_cap] = wp.int32(_channel_next_v323(nv_0.hello_rng, dims.n_radio, dims.source_multichannel,e,r) if (r == src) else 1)
        nv_1.q_pid[e, r, phys] = pid
        nv_1.q_src[e, r, phys] = wp.int8(src)
        nv_1.q_dst[e, r, phys] = wp.int8(dst)
        nv_1.q_seq[e, r, phys] = seq
        # Single per-radio admission sequence shared with DSDV control FIFO.
        nv_1.q_arrival[e, r, phys] = nv_2.tx_arrival_next[e, r]
        nv_2.tx_arrival_next[e, r] += 1
        nv_1.q_expiry[e, r, phys] = exp
        nv_1.q_expiry[e, r, phys + dims.q_cap] = 0  # 0=tx queue, not DSDV waiting list
        nv_1.q_expiry[e, r, phys + 3*dims.q_cap] = 0  # cumulative blackout extension
        nv_1.q_visited[e, r, phys] = vis
        nv_1.q_hops[e, r, phys] = wp.uint8(hops)
        # Original UavNetSim Packet.increase_ttl() counts MAC TX attempts,
        # not just successful relay hops. Separate from custom loop-free q_hops.
        nv_1.q_upstream_ttl[e, r, phys] = wp.uint16(0)
        nv_1.q_entries[e, r, phys] = wp.uint8(ent)
        return phys

    @wp.func
    def _qpop_pos_v67(nb_q_count: wp.array2d(dtype=wp.uint8),nb_q_order: wp.array3d(dtype=wp.uint8),nb_q_used: wp.array3d(dtype=wp.uint8), e: int, r: int, pos: int):
        cnt = int(nb_q_count[e, r])
        if pos < 0 or pos >= cnt:
            return
        phys = int(nb_q_order[e, r, pos])
        nb_q_used[e, r, phys] = wp.uint8(0)
        for i in range(pos, cnt - 1):
            nb_q_order[e, r, i] = nb_q_order[e, r, i + 1]
        nb_q_count[e, r] = wp.uint8(cnt - 1)

    @wp.func
    def _promote_pos_v67(nb_q_order: wp.array3d(dtype=wp.uint8), e: int, r: int, pos: int):
        if pos <= 0:
            return
        phys = nb_q_order[e, r, pos]
        for i in range(pos, 0, -1):
            nb_q_order[e, r, i] = nb_q_order[e, r, i - 1]
        nb_q_order[e, r, 0] = phys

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
    def _v329_exact_delivered(nb_dsdv_delivered_bitmap: wp.array4d(dtype=wp.uint32),nb_overflow: wp.array(dtype=wp.uint8), e: int, rx: int, src: int, seq: int) -> int:
        # Source metric uses an unbounded set of DATA IDs. For our finite
        # 1200-step episode, a bitmap is exact and never silently evicts.
        # Unsupported ids fail closed rather than falsely counting a repeat.
        if seq < 1 or seq > V329_DELIVERED_WORDS * 32:
            nb_overflow[e] = wp.uint8(1)
            return 1
        index = seq - 1
        word = index // 32
        bit = wp.uint32(1) << wp.uint32(index % 32)
        old = nb_dsdv_delivered_bitmap[e, rx, src, word]
        if old & bit != wp.uint32(0):
            return 1
        nb_dsdv_delivered_bitmap[e, rx, src, word] = old | bit
        return 0

    @wp.func
    def _drop_source_pending_v402(nb_now: wp.array(dtype=wp.int32),nb_pending_dst: wp.array3d(dtype=wp.int8),nb_pending_entries: wp.array3d(dtype=wp.uint8),nb_pending_expiry: wp.array3d(dtype=wp.int32),nb_pending_seq: wp.array3d(dtype=wp.int32),nb_pending_valid: wp.array3d(dtype=wp.uint8),nb_q_dst: wp.array3d(dtype=wp.int8),nb_q_seq: wp.array3d(dtype=wp.int32),nb_q_src: wp.array3d(dtype=wp.int8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_q_upstream_ttl: wp.array3d(dtype=wp.uint16),dims:SimDimsV67,
                                  e:int,r:int,phys:int):
        # Drop only ORIGINAL source DATA; a successful hop ACK must retain
        # pending until the end-to-end application acknowledgment returns.
        if (r>=dims.n_uav or phys<0 or phys>=dims.q_cap
                or int(nb_q_type[e,r,phys])!=PKT_DATA
                or int(nb_q_src[e,r,phys])!=r):
            return
        if int(nb_q_upstream_ttl[e,r,phys])>0:
            # D4-06: preserve custody for an ACK already in flight. A bounded
            # 500ms Neighbor82 grace prevents a failed sender's watermark
            # from blocking a new DATA snapshot for the original 10s TTL.
            # Legacy DSDV retains its original long E2E lifetime.
            if dims.neighbor82_v377!=0:
                seq=int(nb_q_seq[e,r,phys]);dst=int(nb_q_dst[e,r,phys])
                cap=nb_now[e]+500000
                for p in range(dims.p_cap):
                    if (nb_pending_valid[e,r,p]!=wp.uint8(0)
                            and int(nb_pending_seq[e,r,p])==seq
                            and int(nb_pending_dst[e,r,p])==dst):
                        nb_pending_expiry[e,r,p]=wp.min(nb_pending_expiry[e,r,p],cap)
                        nb_pending_valid[e,r,p]=wp.uint8(PENDING_ACK_GRACE_V418)
            return
        seq=int(nb_q_seq[e,r,phys]);dst=int(nb_q_dst[e,r,phys])
        for p in range(dims.p_cap):
            if (nb_pending_valid[e,r,p]!=wp.uint8(0)
                    and int(nb_pending_seq[e,r,p])==seq
                    and int(nb_pending_dst[e,r,p])==dst):
                nb_pending_valid[e,r,p]=wp.uint8(0)
                nb_pending_seq[e,r,p]=0
                nb_pending_expiry[e,r,p]=0
                nb_pending_entries[e,r,p]=wp.uint8(0)
                nb_pending_dst[e,r,p]=wp.int8(-1)

    @wp.func
    def _source_attempt_bucket_v318(
        nb_source_attempt_expiry: wp.array4d(dtype=wp.int32),nb_source_attempt_key: wp.array4d(dtype=wp.int32), e: int, radio: int, origin: int, seq: int, now_us: int,
    ) -> int:
        """Collision-resolving fixed-capacity map for UavNetSim Packet attempt dictionary.

        Linear probing must locate an existing live key *past expired tombstones*
        before reusing any expired slot. A genuinely empty slot terminates search.
        Returning -1 fails closed only if all slots are live, not on a hash clash.
        """
        first_reusable = int(-1)
        for probe in range(SOURCE_ATTEMPT_CAP):
            idx = (seq + probe) % SOURCE_ATTEMPT_CAP
            key = int(nb_source_attempt_key[e, radio, origin, idx])
            until = nb_source_attempt_expiry[e, radio, origin, idx]
            if key == seq and until > now_us:
                return idx
            if key == 0:
                return first_reusable if first_reusable >= 0 else idx
            if until <= now_us and first_reusable < 0:
                first_reusable = idx
        return first_reusable


if HAS_WARP:
    @wp.func
    def _source_attempts_used_v395(nb_overflow: wp.array(dtype=wp.uint8),nb_q_seq: wp.array3d(dtype=wp.int32),nb_q_src: wp.array3d(dtype=wp.int8),nb_q_type: wp.array3d(dtype=wp.uint8),nb_q_upstream_ttl: wp.array3d(dtype=wp.uint16),nb_source_attempt_count: wp.array4d(dtype=wp.uint8),nb_source_attempt_expiry: wp.array4d(dtype=wp.int32),nb_source_attempt_key: wp.array4d(dtype=wp.int32),dims:SimDimsV67,
                                    e:int,r:int,phys:int,now_us:int)->int:
        if dims.route_mode!=2 or phys<0:return 0
        if dims.neighbor82_v377!=0 and int(nb_q_type[e,r,phys])==PKT_E2E_ACK:
            return int(nb_q_upstream_ttl[e,r,phys])
        if int(nb_q_type[e,r,phys])!=PKT_DATA:return 0
        org=int(nb_q_src[e,r,phys]);seq=int(nb_q_seq[e,r,phys])
        if org<0 or org>=dims.n_radio or seq<=0:return 0
        b=_source_attempt_bucket_v318(nb_source_attempt_expiry,nb_source_attempt_key,e,r,org,seq,now_us)
        if b<0:
            nb_overflow[e]=wp.uint8(1)
            return dims.max_retx
        if (nb_source_attempt_key[e,r,org,b]==seq and
                nb_source_attempt_expiry[e,r,org,b]>now_us):
            return int(nb_source_attempt_count[e,r,org,b])
        return 0
