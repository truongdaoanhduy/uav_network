"""Equivalent injection with zero-copy descriptors for referenced state fields only."""
import hashlib
from pathlib import Path
import weakref

from zhang_xue.gpu.state_v67 import wp,SimDimsV67,PKT_DATA,PKT_TTL_US,NEVER_US
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_register_admitted_v384
from zhang_xue.gpu.kernels.inject_payload_v388 import _pack_w0_v67
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2

wp.set_module_options({"enable_backward":False})

ORIGINS={'research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py': '57e60522c26c97ace32a8b9b292a4fb7b75fc41ae95847e6a473724392b839b2', 'research/zhang_xue/src/zhang_xue/gpu/kernels/inject_payload_v388.py': '3d33c5b2e258a2f6aa5f0462aa0a9c1d18ce9ef6cb840cd7733ee8c9b119ccef', 'research/zhang_xue/src/zhang_xue/gpu/state_v67.py': '188e2550f0b4bc8b19ab8a039fb5190c7ba9680494de7b1f7cb85d53594769cf'}
INJECT_FIELDS=('ack_origin_gen', 'active_slot', 'frozen', 'hello_rng', 'ledger_gen', 'ledger_neg', 'ledger_pos', 'next_pid', 'next_seq', 'now', 'overflow', 'pdr_cohort_v308_enabled', 'pdr_expiry', 'pdr_expiry_v308', 'pdr_gcs_admitted', 'pdr_gcs_offered', 'pdr_invalid', 'pdr_offer_idx', 'pdr_seq', 'pdr_seq_v308', 'pending_dst', 'pending_entries', 'pending_expiry', 'pending_seq', 'pending_valid', 'pending_word0', 'pending_word1', 'q_arrival', 'q_count', 'q_dst', 'q_entries', 'q_expiry', 'q_hops', 'q_order', 'q_pid', 'q_seq', 'q_src', 'q_type', 'q_upstream_ttl', 'q_used', 'q_visited', 'q_word0', 'q_word1', 'radio_alive', 'source_bench_enabled', 'state', 'stats_drop', 'tx_arrival_next')

@wp.struct
class NetworkInjectViewV421:
    ack_origin_gen: wp.array4d(dtype=wp.int16)
    active_slot: wp.array2d(dtype=wp.int16)
    frozen: wp.array2d(dtype=wp.uint8)
    hello_rng: wp.array2d(dtype=wp.uint64)
    ledger_gen: wp.array4d(dtype=wp.int16)
    ledger_neg: wp.array4d(dtype=wp.uint16)
    ledger_pos: wp.array4d(dtype=wp.uint16)
    next_pid: wp.array(dtype=wp.int32)
    next_seq: wp.array(dtype=wp.int32)
    now: wp.array(dtype=wp.int32)
    overflow: wp.array(dtype=wp.uint8)
    pdr_cohort_v308_enabled: wp.array(dtype=wp.int32)
    pdr_expiry: wp.array3d(dtype=wp.int32)
    pdr_expiry_v308: wp.array3d(dtype=wp.int32)
    pdr_gcs_admitted: wp.array(dtype=wp.int32)
    pdr_gcs_offered: wp.array(dtype=wp.int32)
    pdr_invalid: wp.array2d(dtype=wp.uint8)
    pdr_offer_idx: wp.array2d(dtype=wp.int32)
    pdr_seq: wp.array3d(dtype=wp.int32)
    pdr_seq_v308: wp.array3d(dtype=wp.int32)
    pending_dst: wp.array3d(dtype=wp.int8)
    pending_entries: wp.array3d(dtype=wp.uint8)
    pending_expiry: wp.array3d(dtype=wp.int32)
    pending_seq: wp.array3d(dtype=wp.int32)
    pending_valid: wp.array3d(dtype=wp.uint8)
    pending_word0: wp.array4d(dtype=wp.uint32)
    pending_word1: wp.array4d(dtype=wp.uint32)
    q_arrival: wp.array3d(dtype=wp.int32)
    q_count: wp.array2d(dtype=wp.uint8)
    q_dst: wp.array3d(dtype=wp.int8)
    q_entries: wp.array3d(dtype=wp.uint8)
    q_expiry: wp.array3d(dtype=wp.int32)
    q_hops: wp.array3d(dtype=wp.uint8)
    q_order: wp.array3d(dtype=wp.uint8)
    q_pid: wp.array3d(dtype=wp.int32)
    q_seq: wp.array3d(dtype=wp.int32)
    q_src: wp.array3d(dtype=wp.int8)
    q_type: wp.array3d(dtype=wp.uint8)
    q_upstream_ttl: wp.array3d(dtype=wp.uint16)
    q_used: wp.array3d(dtype=wp.uint8)
    q_visited: wp.array3d(dtype=wp.uint32)
    q_word0: wp.array4d(dtype=wp.uint32)
    q_word1: wp.array4d(dtype=wp.uint32)
    radio_alive: wp.array2d(dtype=wp.uint8)
    source_bench_enabled: wp.array(dtype=wp.uint8)
    state: wp.array2d(dtype=wp.int8)
    stats_drop: wp.array(dtype=wp.int32)
    tx_arrival_next: wp.array2d(dtype=wp.int32)

@wp.func
def _inflight_covers_v305_v421(s: NetworkInjectViewV421, dims: SimDimsV67, e: int, u: int, dst: int, org: int, cid: int, gen: int) -> int:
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
                old_org = int(x & wp.uint32(7))
                old_cid = int(x >> wp.uint32(3) & wp.uint32(511))
                old_gen = int(x >> wp.uint32(12) & wp.uint32(1048575))
            else:
                old_org = int(x & wp.uint32(31))
                old_cid = int(x >> wp.uint32(5) & wp.uint32(4095))
                old_gen = int(x >> wp.uint32(17) & wp.uint32(32767))
            if old_org == org and old_cid == cid and (old_gen >= gen):
                return 1
    return 0

@wp.func
def _pack_pending_entry_v276_v421(s: NetworkInjectViewV421, dims: SimDimsV67, e: int, u: int, dst: int, p_idx: int, org: int, cid: int, cnt: int) -> int:
    if cnt >= dims.k_entries:
        return cnt
    gen = int(s.ledger_gen[e, u, org, cid])
    if gen < 0 or gen <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
        return cnt
    if _inflight_covers_v305_v421(s, dims, e, u, dst, org, cid, gen) != 0:
        return cnt
    s.pending_word0[e, u, p_idx, cnt] = _pack_w0_v67(dims.scalable_wire, org, cid, gen)
    s.pending_word1[e, u, p_idx, cnt] = wp.uint32(s.ledger_pos[e, u, org, cid]) | wp.uint32(s.ledger_neg[e, u, org, cid]) << wp.uint32(16)
    return cnt + 1

@wp.func
def _pack_mule_tier_topk_v384_v421(s: NetworkInjectViewV421, dims: SimDimsV67, e: int, u: int, dst: int, p_idx: int, cnt: int, tier: int, limit: int) -> int:
    if limit <= 0:
        return cnt
    rotation = int(s.now[e]) // 1000000 + int(s.tx_arrival_next[e, u]) - 1
    cap = cnt + limit
    over = int(0)
    for kk in range(dims.n_uav):
        org = ((kk + u + rotation) % dims.n_uav + dims.n_uav) % dims.n_uav if tier == 1 else kk
        if tier == 0 and org != u:
            continue
        if tier == 1 and (org == u or org == dst):
            continue
        for cid in range(dims.num_cells):
            g = int(s.ledger_gen[e, u, org, cid])
            if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                continue
            if _inflight_covers_v305_v421(s, dims, e, u, dst, org, cid, g) != 0:
                continue
            if cnt >= cap:
                over = 1
                break
            cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, org, cid, cnt)
        if over != 0:
            break
    if over == 0:
        return cnt
    cnt = cap - limit
    lo = int(0)
    hi = int(32768)
    for _ in range(16):
        if hi <= lo + 1:
            break
        mid = (lo + hi) // 2
        rank = int(0)
        for org in range(dims.n_uav):
            if tier == 0 and org != u:
                continue
            if tier == 1 and (org == u or org == dst):
                continue
            for cid in range(dims.num_cells):
                g = int(s.ledger_gen[e, u, org, cid])
                if g >= mid and g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]) and (_inflight_covers_v305_v421(s, dims, e, u, dst, org, cid, g) == 0):
                    rank += 1
                    if rank >= limit:
                        break
            if rank >= limit:
                break
        if rank >= limit:
            lo = mid
        else:
            hi = mid
    for pass_id in range(2):
        for kk in range(dims.n_uav):
            org = ((kk + u + rotation) % dims.n_uav + dims.n_uav) % dims.n_uav if tier == 1 else kk
            if tier == 0 and org != u:
                continue
            if tier == 1 and (org == u or org == dst):
                continue
            for jj in range(dims.num_cells):
                cid = (jj + rotation) % dims.num_cells
                g = int(s.ledger_gen[e, u, org, cid])
                if pass_id == 0 and g <= lo:
                    continue
                if pass_id == 1 and g != lo:
                    continue
                cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, org, cid, cnt)
                if cnt >= cap:
                    break
            if cnt >= cap:
                break
        if cnt >= cap:
            break
    return cnt

@wp.func
def _inject_v67_lane_v421(e: int, u: int, s: NetworkInjectViewV421, dims: SimDimsV67, dest: wp.array2d(dtype=wp.int32)):
    if u >= dims.n_uav or s.radio_alive[e, u] == wp.uint8(0):
        return
    dst = dest[e, u]
    if dst < 0 or dst >= dims.n_radio or dst == u:
        return
    now = s.now[e]
    w = dims.p_cap // dims.n_uav
    base = (dst if dst < u else dst - 1) * w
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
        over_limit = int(0)
        for cid in range(dims.num_cells):
            g = int(s.ledger_gen[e, u, u, cid])
            if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                continue
            if _inflight_covers_v305_v421(s, dims, e, u, dst, u, cid, g) != 0:
                continue
            if cnt >= dims.k_entries:
                over_limit = 1
                break
            cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, u, cid, cnt)
        if over_limit != 0:
            cnt = int(0)
            low = int(0)
            high = int(32768)
            for _ in range(16):
                if high <= low + 1:
                    break
                mid = (low + high) // 2
                rank = int(0)
                for cid in range(dims.num_cells):
                    g = int(s.ledger_gen[e, u, u, cid])
                    if g >= mid and g > int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]) and (_inflight_covers_v305_v421(s, dims, e, u, dst, u, cid, g) == 0):
                        rank += 1
                if rank >= dims.k_entries:
                    low = mid
                else:
                    high = mid
            for priority_pass in range(2):
                for cid in range(dims.num_cells):
                    g = int(s.ledger_gen[e, u, u, cid])
                    if priority_pass == 0 and g <= low:
                        continue
                    if priority_pass == 1 and g != low:
                        continue
                    cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, u, cid, cnt)
                    if cnt >= dims.k_entries:
                        break
                if cnt >= dims.k_entries:
                    break
    elif dims.neighbor82_v377 == 0:
        for pass_id in range(2):
            for org in range(dims.n_uav):
                if pass_id == 0 and org != u:
                    continue
                if pass_id == 1 and (org == u or org == dst):
                    continue
                for cid in range(dims.num_cells):
                    cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, org, cid, cnt)
                    if cnt >= dims.k_entries:
                        break
                if cnt >= dims.k_entries:
                    break
            if cnt >= dims.k_entries:
                break
    else:
        too_many = int(0)
        for pass_id in range(2):
            for org in range(dims.n_uav):
                if pass_id == 0 and org != u:
                    continue
                if pass_id == 1 and (org == u or org == dst):
                    continue
                for cid in range(dims.num_cells):
                    g = int(s.ledger_gen[e, u, org, cid])
                    if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                        continue
                    if _inflight_covers_v305_v421(s, dims, e, u, dst, org, cid, g) != 0:
                        continue
                    if cnt >= dims.k_entries:
                        too_many = 1
                        break
                    cnt = _pack_pending_entry_v276_v421(s, dims, e, u, dst, p_idx, org, cid, cnt)
                if too_many != 0:
                    break
            if too_many != 0:
                break
        if too_many != 0:
            cnt = 0
            peer_quota = wp.max(1, dims.k_entries // 4)
            own_eligible = int(0)
            for cid in range(dims.num_cells):
                g = int(s.ledger_gen[e, u, u, cid])
                if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                    continue
                if _inflight_covers_v305_v421(s, dims, e, u, dst, u, cid, g) != 0:
                    continue
                own_eligible += 1
                if own_eligible >= dims.k_entries - peer_quota:
                    break
            if own_eligible < dims.k_entries - peer_quota:
                peer_quota = dims.k_entries - own_eligible
            cnt = _pack_mule_tier_topk_v384_v421(s, dims, e, u, dst, p_idx, cnt, 1, peer_quota)
            cnt = _pack_mule_tier_topk_v384_v421(s, dims, e, u, dst, p_idx, cnt, 0, dims.k_entries - cnt)
    if cnt == 0:
        return
    if s.source_bench_enabled[e] != wp.uint8(0):
        s.overflow[e] = wp.uint8(1)
        return
    pid = wp.atomic_add(s.next_pid, e, 1)
    seq = wp.atomic_add(s.next_seq, e, 1)
    exp_us = wp.min(NEVER_US - 1, now + PKT_TTL_US)
    if dims.enable_pdr_audit != 0 and dst == dims.gcs_id:
        wp.atomic_add(s.pdr_gcs_offered, e, 1)
    slot = _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot, frozen=s.frozen, hello_rng=s.hello_rng, now=s.now, pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled, pdr_expiry=s.pdr_expiry, pdr_expiry_v308=s.pdr_expiry_v308, pdr_offer_idx=s.pdr_offer_idx, pdr_seq=s.pdr_seq, pdr_seq_v308=s.pdr_seq_v308, pending_dst=s.pending_dst, pending_entries=s.pending_entries, pending_expiry=s.pending_expiry, pending_seq=s.pending_seq, pending_valid=s.pending_valid), NV411_qpush_v67_1(q_arrival=s.q_arrival, q_count=s.q_count, q_dst=s.q_dst, q_entries=s.q_entries, q_expiry=s.q_expiry, q_hops=s.q_hops, q_order=s.q_order, q_pid=s.q_pid, q_seq=s.q_seq, q_src=s.q_src, q_type=s.q_type, q_upstream_ttl=s.q_upstream_ttl, q_used=s.q_used, q_visited=s.q_visited, state=s.state), NV411_qpush_v67_2(stats_drop=s.stats_drop, tx_arrival_next=s.tx_arrival_next), dims, e, u, PKT_DATA, pid, u, dst, seq, exp_us, wp.uint32(1) << wp.uint32(u), 0, cnt)
    if slot >= 0:
        if dims.enable_pdr_audit != 0 and dst == dims.gcs_id:
            pdr_register_admitted_v384(s.pdr_cohort_v308_enabled, s.pdr_expiry, s.pdr_expiry_v308, s.pdr_invalid, s.pdr_offer_idx, s.pdr_seq, s.pdr_seq_v308, e, u, seq, exp_us)
            wp.atomic_add(s.pdr_gcs_admitted, e, 1)
        for k in range(cnt):
            s.q_word0[e, u, slot, k] = s.pending_word0[e, u, p_idx, k]
            s.q_word1[e, u, slot, k] = s.pending_word1[e, u, p_idx, k]
        s.pending_seq[e, u, p_idx] = seq
        s.pending_dst[e, u, p_idx] = wp.int8(dst)
        s.pending_valid[e, u, p_idx] = wp.uint8(1)
        s.pending_expiry[e, u, p_idx] = exp_us
        s.pending_entries[e, u, p_idx] = wp.uint8(cnt)

@wp.kernel
def inject_v421(s: NetworkInjectViewV421, dims: SimDimsV67, dest: wp.array2d(dtype=wp.int32)):
    e, u = wp.tid()
    if u != 0:
        return
    for j in range(dims.n_uav):
        if s.overflow[e] != wp.uint8(0):
            break
        _inject_v67_lane_v421(e, j, s, dims, dest)

@wp.kernel
def inject_unfailed_v421(s: NetworkInjectViewV421, dims: SimDimsV67, dest: wp.array2d(dtype=wp.int32), failed: wp.array(dtype=wp.uint8)):
    e, u = wp.tid()
    if u != 0:
        return
    if failed[e] == wp.uint8(0):
        for j in range(dims.n_uav):
            if s.overflow[e] != wp.uint8(0):
                break
            _inject_v67_lane_v421(e, j, s, dims, dest)


def make_inject_view(state):
    view=NetworkInjectViewV421()
    for name in INJECT_FIELDS:setattr(view,name,getattr(state,name))
    return view


class NarrowInjectLaunchV421:
    def __init__(self,original):
        root=Path(__file__).resolve().parents[2]
        for name,digest in ORIGINS.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Original injection ABI/source changed: '+name)
        self.original=(weakref.WeakMethod(original) if getattr(original,'__self__',None) is not None
                       else lambda:original)
        self.cache={}

    def __call__(self,kernel,dim,args):
        from zhang_xue.gpu.kernels.inject_v67 import inject_v67,inject_v67_unfailed
        if kernel is inject_v67 or kernel is inject_v67_unfailed:
            state=args[0];saved=self.cache.get(id(state))
            if saved is None or saved[0] is not state:
                saved=(state,make_inject_view(state));self.cache[id(state)]=saved
            args=[saved[1],*args[1:]]
            kernel=inject_v421 if kernel is inject_v67 else inject_unfailed_v421
        original=self.original()
        if original is None:raise RuntimeError('Injection source world was released')
        return original(kernel,dim,args)
