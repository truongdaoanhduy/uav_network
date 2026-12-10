"""v6.7/v7.1 Parameterized Warp Sense, Dirty-Dest, Compact-3 Resolver & Injection Kernels."""
from __future__ import annotations

from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from .pdr_v251 import pdr_register_admitted_v384

from zhang_xue.gpu.state_v67 import (
    FAULT_GENERATION,
    HAS_WARP,
    PKT_DATA,
    PKT_TTL_US,
    NetworkBuffersV67,
    SimDimsV67,
    wp,
)

if HAS_WARP:
    @wp.func
    def _pack_w0_v67(scalable: int, org: int, cid: int, gen: int) -> wp.uint32:
        if scalable == 0:
            o = wp.uint32(org) & wp.uint32(0x7)
            c = (wp.uint32(cid) & wp.uint32(0x1FF)) << wp.uint32(3)
            g = (wp.uint32(gen) & wp.uint32(0xFFFFF)) << wp.uint32(12)
            return o | c | g
        o = wp.uint32(org) & wp.uint32(0x1F)
        c = (wp.uint32(cid) & wp.uint32(0xFFF)) << wp.uint32(5)
        g = (wp.uint32(gen) & wp.uint32(0x7FFF)) << wp.uint32(17)
        return o | c | g

    @wp.kernel
    def validate_sensing_generations_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        cell_id: wp.array2d(dtype=wp.int32),
        t_s: int,
    ):
        # One owner writes each environment's fault byte. A separate launch
        # validates every UAV before the parallel evidence kernel can mutate it.
        e = wp.tid()
        if s.overflow[e] != wp.uint8(0):
            return
        for u in range(dims.n_uav):
            cid = cell_id[e, u]
            if cid >= 0 and cid < dims.num_cells:
                if t_s <= int(s.ledger_gen[e, u, u, cid]):
                    s.overflow[e] = wp.uint8(FAULT_GENERATION)
                    return

    @wp.kernel
    def sense_batch_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        cell_id: wp.array2d(dtype=wp.int32),
        detected: wp.array2d(dtype=wp.int32),
        t_s: int,
    ):
        e, u = wp.tid()
        if u >= dims.n_uav or s.overflow[e] != wp.uint8(0):
            return
        cid = cell_id[e, u]
        if cid < 0 or cid >= dims.num_cells:
            return
        det = detected[e, u]
        if dims.aoi_ewma != 0:
            last_t = int(s.ledger_gen[e, u, u, cid])
            ep = float(int(s.ledger_pos[e, u, u, cid])) / 256.0
            en = float(int(s.ledger_neg[e, u, u, cid])) / 256.0
            if last_t >= 0 and t_s > last_t:
                decay = wp.exp(-dims.aoi_eta * float(t_s - last_t))
                ep = ep * decay
                en = en * decay
            if det != 0:
                ep = ep + 1.0
            else:
                en = en + 1.0
            s.ledger_pos[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(ep * 256.0)), 0, 65535))
            s.ledger_neg[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(en * 256.0)), 0, 65535))
        else:
            if det != 0:
                s.ledger_pos[e, u, u, cid] = wp.uint16(wp.min(65535, int(s.ledger_pos[e, u, u, cid]) + 1))
            else:
                s.ledger_neg[e, u, u, cid] = wp.uint16(wp.min(65535, int(s.ledger_neg[e, u, u, cid]) + 1))
        s.ledger_gen[e, u, u, cid] = wp.int16(wp.min(32767, wp.max(0, t_s)))

    @wp.func
    def _compute_dirty_dest_v67_lane(
        e: int, u: int, dst: int,
        s: NetworkBuffersV67,
        dims: SimDimsV67,
    ):
        if u >= dims.n_uav or dst >= dims.n_radio:
            return
        if u == dst or s.radio_alive[e, u] == wp.uint8(0):
            s.dirty_dest[e, u, dst] = wp.uint8(0)
            return
        base = (dst if dst < u else (dst - 1)) * (dims.p_cap // dims.n_uav)
        w = dims.p_cap // dims.n_uav
        active = int(0)
        for j in range(w):
            idx = base + j
            if s.pending_valid[e, u, idx] != wp.uint8(0) and s.pending_expiry[e, u, idx] > s.now[e]:
                active += 1
        if active >= w:
            s.dirty_dest[e, u, dst] = wp.uint8(0)
            return
        found = wp.uint8(0)
        for cid in range(dims.num_cells):
            if int(s.ledger_gen[e, u, u, cid]) > int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                found = wp.uint8(1)
                break
        if found == wp.uint8(0) and dims.enable_data_mule != 0:
            for org in range(dims.n_uav):
                if org == u or org == dst:
                    continue
                base = org * dims.num_cells
                for cid in range(dims.num_cells):
                    if int(s.ledger_gen[e, u, org, cid]) > int(s.ack_origin_gen[e, u, dst, base + cid]):
                        found = wp.uint8(1)
                        break
                if found != wp.uint8(0):
                    break
        s.dirty_dest[e, u, dst] = found

    @wp.kernel
    def compute_dirty_dest_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
    ):
        e, u, dst = wp.tid()
        _compute_dirty_dest_v67_lane(e, u, dst, s, dims)

    @wp.kernel
    def compute_dirty_dest_v67_unfailed(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        failed: wp.array(dtype=wp.uint8),
    ):
        e, u, dst = wp.tid()
        if failed[e] == wp.uint8(0):
            _compute_dirty_dest_v67_lane(e, u, dst, s, dims)

    @wp.func
    def _resolve_compact3_v67_lane(
        e: int, u: int,
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        actions: wp.array2d(dtype=wp.int32),
        pos_xy: wp.array3d(dtype=wp.float32),
        dest_out: wp.array2d(dtype=wp.int32),
    ):
        if u >= dims.n_uav:
            return
        act = actions[e, u]
        if act <= 0 or act > 2 or s.radio_alive[e, u] == wp.uint8(0):
            dest_out[e, u] = -1
            return
        if act == 1:
            if s.dirty_dest[e, u, dims.gcs_id] != wp.uint8(0):
                wp.atomic_add(s.pdr_gcs_requested, e, 1)
            dest_out[e, u] = dims.gcs_id if (s.dirty_dest[e, u, dims.gcs_id] != wp.uint8(0) and s.route_hop[e, u, dims.gcs_id] >= 0 and s.route_expiry[e, u, dims.gcs_id] > s.now[e]) else -1
            return
        if dims.enable_peer == 0:
            dest_out[e, u] = -1
            return
        if dims.decentralized_peer_select != 0:
            best = int(-1)
            best_hops = int(128)
            # Route knowledge and dirty watermarks belong to this UAV. Hidden
            # peer positions/aliveness cannot influence the local policy.
            for p in range(dims.n_uav):
                if p == u or s.dirty_dest[e, u, p] == wp.uint8(0):
                    continue
                if s.route_expiry[e, u, p] <= s.now[e] or int(s.route_hop[e, u, p]) < 0:
                    continue
                hops = int(s.route_dist[e, u, p])
                if hops > 0 and hops <= dims.max_hops and hops < best_hops:
                    best_hops = hops
                    best = p
            dest_out[e, u] = best
            return
        ux, uy = pos_xy[e, u, 0], pos_xy[e, u, 1]
        best = int(-1)
        best_d2 = float(1.0e30)
        for p in range(dims.n_uav):
            if p == u or s.radio_alive[e, p] == wp.uint8(0) or s.dirty_dest[e, u, p] == wp.uint8(0):
                continue
            dx = pos_xy[e, p, 0] - ux
            dy = pos_xy[e, p, 1] - uy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best = p
        dest_out[e, u] = best

    @wp.kernel
    def resolve_compact3_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        actions: wp.array2d(dtype=wp.int32),
        pos_xy: wp.array3d(dtype=wp.float32),
        dest_out: wp.array2d(dtype=wp.int32),
    ):
        e, u = wp.tid()
        _resolve_compact3_v67_lane(e, u, s, dims, actions, pos_xy, dest_out)

    @wp.kernel
    def resolve_compact3_v67_unfailed(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        actions: wp.array2d(dtype=wp.int32),
        pos_xy: wp.array3d(dtype=wp.float32),
        dest_out: wp.array2d(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8),
        action_mask: wp.array3d(dtype=wp.uint8),
    ):
        e, u = wp.tid()
        if failed[e] != wp.uint8(0):
            return
        a = actions[e, u]
        # V80 advertises local RF outage through the action mask, while
        # radio_alive tracks battery and can remain true inside a blackout.
        # Masked application requests are no-send; transit/HELLO still use MAC.
        if a == 1 and action_mask[e, u, 1] == wp.uint8(0) and s.dirty_dest[e, u, dims.gcs_id] != wp.uint8(0):
            wp.atomic_add(s.pdr_gcs_requested, e, 1)
        if a <= 0 or a > 2 or action_mask[e, u, a] == wp.uint8(0):
            dest_out[e, u] = -1
            return
        _resolve_compact3_v67_lane(e, u, s, dims, actions, pos_xy, dest_out)

    @wp.func
    def _inflight_covers_v305(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, org: int, cid: int, gen: int,
    ) -> int:
        # For W>1, do not send the same or an older origin/cell generation
        # while an equal/newer snapshot is already awaiting destination ACK.
        # W=1 retains the frozen fast path (all injection is blocked).
        if dims.p_cap <= dims.n_uav:
            return 0
        w = dims.p_cap // dims.n_uav
        base = (dst if dst < u else dst - 1) * w
        for j in range(w):
            idx = base + j
            if s.pending_valid[e, u, idx] == wp.uint8(0) or s.pending_expiry[e, u, idx] <= s.now[e]:
                continue
            ent = int(s.pending_entries[e, u, idx])
            for k in range(dims.k_entries):
                if k >= ent:
                    break
                x = s.pending_word0[e, u, idx, k]
                if dims.scalable_wire == 0:
                    old_org = int(x & wp.uint32(0x7))
                    old_cid = int((x >> wp.uint32(3)) & wp.uint32(0x1FF))
                    old_gen = int((x >> wp.uint32(12)) & wp.uint32(0xFFFFF))
                else:
                    old_org = int(x & wp.uint32(0x1F))
                    old_cid = int((x >> wp.uint32(5)) & wp.uint32(0xFFF))
                    old_gen = int((x >> wp.uint32(17)) & wp.uint32(0x7FFF))
                if old_org == org and old_cid == cid and old_gen >= gen:
                    return 1
        return 0

    @wp.func
    def _pack_pending_entry_v276(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, p_idx: int, org: int, cid: int, cnt: int,
    ) -> int:
        if cnt >= dims.k_entries:
            return cnt
        gen = int(s.ledger_gen[e, u, org, cid])
        if gen < 0 or gen <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
            return cnt
        if _inflight_covers_v305(s, dims, e, u, dst, org, cid, gen) != 0:
            return cnt
        s.pending_word0[e, u, p_idx, cnt] = _pack_w0_v67(dims.scalable_wire, org, cid, gen)
        s.pending_word1[e, u, p_idx, cnt] = (
            wp.uint32(s.ledger_pos[e, u, org, cid])
            | (wp.uint32(s.ledger_neg[e, u, org, cid]) << wp.uint32(16))
        )
        return cnt + 1

    @wp.func
    def _pack_mule_tier_topk_v384(s: NetworkBuffersV67, dims: SimDimsV67,
                                 e: int, u: int, dst: int, p_idx: int,
                                 cnt: int, tier: int, limit: int) -> int:
        # tier=0: own origin, tier=1: peer origins excluding destination.
        # Normal <=limit path is linear; overflow selects most recent gen,
        # ties rotate source order by packet sequence to avoid fixed-ID bias.
        if limit <= 0:
            return cnt
        cap=cnt+limit
        over=int(0)
        for kk in range(dims.n_uav):
            org=(kk+u+(int(s.now[e])//1000000)) % dims.n_uav if tier==1 else kk
            if tier==0 and org!=u:
                continue
            if tier==1 and (org==u or org==dst):
                continue
            for cid in range(dims.num_cells):
                g=int(s.ledger_gen[e,u,org,cid])
                if g<0 or g<=int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid]):
                    continue
                if _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)!=0:
                    continue
                if cnt>=cap:
                    over=1
                    break
                cnt=_pack_pending_entry_v276(s,dims,e,u,dst,p_idx,org,cid,cnt)
            if over!=0:
                break
        if over==0:
            return cnt
        cnt=cap-limit
        lo=int(0)
        hi=int(32768)
        for _ in range(16):
            if hi<=lo+1:
                break
            mid=(lo+hi)//2
            rank=int(0)
            for org in range(dims.n_uav):
                if tier==0 and org!=u:
                    continue
                if tier==1 and (org==u or org==dst):
                    continue
                for cid in range(dims.num_cells):
                    g=int(s.ledger_gen[e,u,org,cid])
                    if (g>=mid and g>int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid])
                            and _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)==0):
                        rank+=1
            if rank>=limit:
                lo=mid
            else:
                hi=mid
        for pass_id in range(2):
            for kk in range(dims.n_uav):
                org=(kk+u+(int(s.now[e])//1000000)) % dims.n_uav if tier==1 else kk
                if tier==0 and org!=u:
                    continue
                if tier==1 and (org==u or org==dst):
                    continue
                for jj in range(dims.num_cells):
                    cid=(jj+(int(s.now[e])//1000000)) % dims.num_cells
                    g=int(s.ledger_gen[e,u,org,cid])
                    if pass_id==0 and g<=lo:
                        continue
                    if pass_id==1 and g!=lo:
                        continue
                    cnt=_pack_pending_entry_v276(s,dims,e,u,dst,p_idx,org,cid,cnt)
                    if cnt>=cap:
                        break
                if cnt>=cap:
                    break
            if cnt>=cap:
                break
        return cnt

    @wp.func
    def _inject_v67_lane(
        e: int, u: int,
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dest: wp.array2d(dtype=wp.int32),
    ):
        if u >= dims.n_uav or s.radio_alive[e, u] == wp.uint8(0):
            return
        dst = dest[e, u]
        if dst < 0 or dst >= dims.n_radio or dst == u:
            return
        now = s.now[e]
        # Reserve a distinct immutable snapshot for each outstanding request.
        # Sequence-number matched ACKs can arrive out of order; never overwrite
        # an unexpired packet's pending words or its destination identity.
        w = dims.p_cap // dims.n_uav
        base = (dst if dst < u else (dst - 1)) * w
        p_idx = int(-1)
        for j in range(w):
            idx = base + j
            if s.pending_valid[e, u, idx] == wp.uint8(0):
                p_idx = idx
                break
            if s.pending_expiry[e, u, idx] <= now:
                s.pending_valid[e, u, idx] = wp.uint8(0)
                p_idx = idx
                break
        if p_idx < 0:
            return
        cnt = int(0)
        if dims.enable_data_mule == 0:
            # V276: If a DATA packet would exceed K=62, send the K freshest
            # own-origin entries; CPU ledger.py selects this same K-set.
            # Fast path leaves normal small packets byte-for-byte unchanged.
            # One-pass fast path: identical V275 entries for <=K dirty.
            # Only enter the high-cost recency selector if a (K+1)th
            # independent own-origin entry actually exists.
            over_limit = int(0)
            for cid in range(dims.num_cells):
                g = int(s.ledger_gen[e, u, u, cid])
                if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                    continue
                if _inflight_covers_v305(s, dims, e, u, dst, u, cid, g) != 0:
                    continue
                if cnt >= dims.k_entries:
                    over_limit = 1
                    break
                cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, u, cid, cnt)
            if over_limit != 0:
                cnt = int(0)  # discard first-K candidate; pick top-K by generation
                # Select the largest generation threshold for which at least K
                # dirty records survive. Binary search [0,32767] (int16 wire).
                low = int(0)
                high = int(32768)
                for _ in range(16):
                    if high <= low + 1:
                        break
                    mid = (low + high) // 2
                    rank = int(0)
                    for cid in range(dims.num_cells):
                        g = int(s.ledger_gen[e, u, u, cid])
                        if (g >= mid and g > int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid])
                                and _inflight_covers_v305(s, dims, e, u, dst, u, cid, g) == 0):
                            rank += 1
                    if rank >= dims.k_entries:
                        low = mid
                    else:
                        high = mid
                # All generations above threshold, then threshold ties by cid.
                # Packet entry order is immaterial to per-packet E2E ACK.
                for priority_pass in range(2):
                    for cid in range(dims.num_cells):
                        g = int(s.ledger_gen[e, u, u, cid])
                        if priority_pass == 0 and g <= low:
                            continue
                        if priority_pass == 1 and g != low:
                            continue
                        cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, u, cid, cnt)
                        if cnt >= dims.k_entries:
                            break
                    if cnt >= dims.k_entries:
                        break
        else:
            if dims.neighbor82_v377 == 0:
                # Frozen V302/V340 legacy packet-order behavior.
                for pass_id in range(2):
                    for org in range(dims.n_uav):
                        if pass_id == 0 and org != u:
                            continue
                        if pass_id == 1 and (org == u or org == dst):
                            continue
                        for cid in range(dims.num_cells):
                            cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, org, cid, cnt)
                            if cnt >= dims.k_entries:
                                break
                        if cnt >= dims.k_entries:
                            break
                    if cnt >= dims.k_entries:
                        break
            else:
                # Preserve byte-for-byte own-first layout when <=K eligible.
                # The original stopped at K even if a newer cid>=K existed.
                too_many=int(0)
                for pass_id in range(2):
                    for org in range(dims.n_uav):
                        if pass_id==0 and org!=u:
                            continue
                        if pass_id==1 and (org==u or org==dst):
                            continue
                        for cid in range(dims.num_cells):
                            g=int(s.ledger_gen[e,u,org,cid])
                            if g<0 or g<=int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid]):
                                continue
                            if _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)!=0:
                                continue
                            if cnt>=dims.k_entries:
                                too_many=1
                                break
                            cnt=_pack_pending_entry_v276(s,dims,e,u,dst,p_idx,org,cid,cnt)
                        if too_many!=0:
                            break
                    if too_many!=0:
                        break
                if too_many!=0:
                    # Bounded 1/4 peer quota ensures an always-dirty own map
                    # cannot permanently starve upstream peer-origin evidence.
                    # A reserved slot not used by peers returns to own origin.
                    cnt=0
                    peer_quota=wp.max(1,dims.k_entries//4)
                    # The peer reservation is a *minimum*, not a hard cap.
                    # Fill every unused own slot with peer entries when own
                    # has fewer eligible cells, without duplicating ACKed or
                    # in-flight cells (same guards as _pack_pending_entry).
                    own_eligible=int(0)
                    for cid in range(dims.num_cells):
                        g=int(s.ledger_gen[e,u,u,cid])
                        if g<0 or g<=int(s.ack_origin_gen[e,u,dst,u*dims.num_cells+cid]):
                            continue
                        if _inflight_covers_v305(s,dims,e,u,dst,u,cid,g)!=0:
                            continue
                        own_eligible+=1
                    if own_eligible<dims.k_entries-peer_quota:
                        peer_quota=dims.k_entries-own_eligible
                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
        if cnt == 0:
            return
        if s.source_bench_enabled[e] != wp.uint8(0):
            # Never silently inject Actor DS traffic into source-generated
            # DATA benchmark, even if the benchmark was enabled earlier.
            s.overflow[e] = wp.uint8(1)
            return
        pid = wp.atomic_add(s.next_pid, e, 1)
        seq = wp.atomic_add(s.next_seq, e, 1)
        if dims.enable_pdr_audit != 0 and dst == dims.gcs_id:
            wp.atomic_add(s.pdr_gcs_offered, e, 1)
        slot = _qpush_v67(
            s, dims, e, u, PKT_DATA, pid, u, dst, seq,
            now + PKT_TTL_US, wp.uint32(1) << wp.uint32(u), 0, cnt,
        )
        if slot >= 0:
            if dims.enable_pdr_audit != 0 and dst == dims.gcs_id:
                pdr_register_admitted_v384(s, e, u, seq, now + PKT_TTL_US)
                wp.atomic_add(s.pdr_gcs_admitted,e,1)
            for k in range(cnt):
                s.q_word0[e, u, slot, k] = s.pending_word0[e, u, p_idx, k]
                s.q_word1[e, u, slot, k] = s.pending_word1[e, u, p_idx, k]
            s.pending_seq[e, u, p_idx] = seq
            s.pending_dst[e, u, p_idx] = wp.int8(dst)
            s.pending_valid[e, u, p_idx] = wp.uint8(1)
            s.pending_expiry[e, u, p_idx] = now + PKT_TTL_US
            s.pending_entries[e, u, p_idx] = wp.uint8(cnt)

    @wp.kernel
    def inject_v67(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dest: wp.array2d(dtype=wp.int32),
    ):
        e, u = wp.tid()
        _inject_v67_lane(e, u, s, dims, dest)

    @wp.kernel
    def inject_v67_unfailed(
        s: NetworkBuffersV67,
        dims: SimDimsV67,
        dest: wp.array2d(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8),
    ):
        e, u = wp.tid()
        if failed[e] == wp.uint8(0):
            _inject_v67_lane(e, u, s, dims, dest)
