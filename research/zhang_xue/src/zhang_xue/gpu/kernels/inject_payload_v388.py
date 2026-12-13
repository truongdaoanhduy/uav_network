"""Payload encoding, deduplication and data-mule selection helpers."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,SimDimsV67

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
        # Rotate equal-generation ties with this radio's admission history
        # and mission time, independently of other radios' packet IDs.
        if limit <= 0:
            return cnt
        rotation=int(s.now[e])//1000000+int(s.tx_arrival_next[e,u])-1
        cap=cnt+limit
        over=int(0)
        for kk in range(dims.n_uav):
            org=((kk+u+rotation) % dims.n_uav + dims.n_uav) % dims.n_uav if tier==1 else kk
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
                            break
                if rank>=limit:
                    break
            if rank>=limit:
                lo=mid
            else:
                hi=mid
        for pass_id in range(2):
            for kk in range(dims.n_uav):
                org=((kk+u+rotation) % dims.n_uav + dims.n_uav) % dims.n_uav if tier==1 else kk
                if tier==0 and org!=u:
                    continue
                if tier==1 and (org==u or org==dst):
                    continue
                for jj in range(dims.num_cells):
                    cid=(jj+rotation) % dims.num_cells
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

