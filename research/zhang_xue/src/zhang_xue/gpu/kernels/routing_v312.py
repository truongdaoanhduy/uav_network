"""V312 GPU ports of pinned UavNetSim routing/greedy and routing/dsdv primitives.

Source commit: c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
Data plane: existing MAC/PHY; only the network route table is changed when
dims.route_mode!=0. Never silently claim the application's path-vector=DSDV.

Greedy is source-like: original best_neighbor reads destination Drone.coords
globally; this kernel likewise uses the app-owned route_xyz. That is a
NETWORK-LAYER simulation oracle, not a value exported to actor observation.
DSDV is keyed by destination sequence number. Pinned upstream's unusual
same-seq comparison is advertised_metric < stored_metric, faithfully retained.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NEVER_US, ROUTE_TTL_US, DSDV_PURGE_US, DSDV_CTRL_CAP, DSDV_SEEN_CAP, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, ST_TX, NetworkBuffersV67, SimDimsV67, wp
from zhang_xue.gpu.kernels.mac_rng_v251 import mac_next_state_v251, mac_draw_v251

if HAS_WARP:
    from zhang_xue.gpu.network_view_v411_v312_handle_hello import NV411_v312_handle_hello_0,NV411_v312_handle_hello_1,NV411_v312_handle_hello_2
    from zhang_xue.gpu.network_view_v411_v312_hello_due import NV411_v312_hello_due_0,NV411_v312_hello_due_1
    from zhang_xue.gpu.network_view_v411_v315_purge_dsdv import NV411_v315_purge_dsdv_0,NV411_v315_purge_dsdv_1

    @wp.func
    def _v315_ctrl_enqueue(nb_dsdv_control_enqueued: wp.array(dtype=wp.int32),nb_dsdv_control_lost: wp.array(dtype=wp.int32),nb_dsdv_ctrl_arrival: wp.array3d(dtype=wp.int32),nb_dsdv_ctrl_count: wp.array2d(dtype=wp.uint8),nb_dsdv_ctrl_head: wp.array2d(dtype=wp.uint8),nb_dsdv_ctrl_ids: wp.array3d(dtype=wp.int32),nb_hello_pending: wp.array2d(dtype=wp.uint8),nb_hello_rng: wp.array2d(dtype=wp.uint64),nb_overflow: wp.array(dtype=wp.uint8),nb_route_seq: wp.array3d(dtype=wp.int32),nb_stats_control_generated_v312: wp.array(dtype=wp.int32),nb_tx_arrival_next: wp.array2d(dtype=wp.int32), dims: SimDimsV67, e: int, r: int, token: int, forwarded_ch: int):
        """Exact generated-packet FIFO until bounded capacity; overflow FAILS closed.

        token < 0 means periodic HELLO; token > 0 means forwarded or
        freshly-triggered DSDV 'immediate' HELLO with preserved packet ID.
        UavNetSim's source HELLO queue is unbounded; this CUDA queue
        reserves 200 entries (matching source DATA max_queue_size, NOT a
        claim of unbounded parity). Explicit overflow remains fail-closed.
        """
        count = int(nb_dsdv_ctrl_count[e, r])
        if count >= DSDV_CTRL_CAP:
            nb_overflow[e] = wp.uint8(1)
            wp.atomic_add(nb_dsdv_control_lost, e, 1)
            return
        tail = (int(nb_dsdv_ctrl_head[e, r]) + count) % DSDV_CTRL_CAP
        nb_dsdv_ctrl_ids[e, r, tail] = token
        nb_dsdv_ctrl_ids[e,r,tail+2*DSDV_CTRL_CAP] = nb_route_seq[e,r,r] if dims.neighbor82_v377 != 0 else -1
        nb_dsdv_ctrl_arrival[e, r, tail] = nb_tx_arrival_next[e, r]
        nb_tx_arrival_next[e, r] += 1
        if dims.source_multichannel == 0:
            nb_dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(1)
        elif forwarded_ch > 0:
            # Reserved for exact packet-channel replay in isolated tests.
            # V323 active DSDV generated/forwarded HELLO always uses a NEW channel draw.
            nb_dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(forwarded_ch)
        else:
            st = mac_next_state_v251(nb_hello_rng[e,r+dims.n_radio])
            nb_hello_rng[e,r+dims.n_radio] = st
            idx = int(mac_draw_v251(st) % wp.uint32(3))
            nb_dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(SOURCE_CH_0 if idx == 0 else (SOURCE_CH_1 if idx == 1 else SOURCE_CH_2))
        nb_dsdv_ctrl_count[e, r] = wp.uint8(count + 1)
        nb_hello_pending[e, r] = wp.uint8(1)
        wp.atomic_add(nb_dsdv_control_enqueued, e, 1)
        wp.atomic_add(nb_stats_control_generated_v312, e, 1)

    @wp.func
    def _v315_ctrl_pop(nb_dsdv_ctrl_count: wp.array2d(dtype=wp.uint8),nb_dsdv_ctrl_head: wp.array2d(dtype=wp.uint8),nb_dsdv_ctrl_ids: wp.array3d(dtype=wp.int32),nb_hello_pending: wp.array2d(dtype=wp.uint8),nb_overflow: wp.array(dtype=wp.uint8), e: int, r: int) -> int:
        count = int(nb_dsdv_ctrl_count[e, r])
        if count <= 0:
            nb_overflow[e] = wp.uint8(1)
            return 0
        head = int(nb_dsdv_ctrl_head[e, r])
        token = nb_dsdv_ctrl_ids[e, r, head]
        nb_dsdv_ctrl_ids[e, r, head] = 0
        nb_dsdv_ctrl_head[e, r] = wp.uint8((head + 1) % DSDV_CTRL_CAP)
        nb_dsdv_ctrl_count[e, r] = wp.uint8(count - 1)
        nb_hello_pending[e, r] = wp.uint8(1 if count > 1 else 0)
        return token

    @wp.func
    def _v315_seen_trigger(nb_dsdv_seen_ids: wp.array3d(dtype=wp.int32),nb_overflow: wp.array(dtype=wp.uint8), e: int, r: int, packet_id: int) -> int:
        """Source Dsdv.processed_hello_packet: retain every immediate ID.

        Original Python list never evicts IDs within an episode. A rolling
        ring silently forgets old identifiers, corrupting trigger flooding.
        GPU uses exact open-addressed set, bounded 1024 per radio, and fails
        closed if all slots occupied. No false duplicate or silent eviction.
        """
        if packet_id <= 0:
            return 1
        probe = int(0)
        bucket = packet_id % DSDV_SEEN_CAP
        while probe < DSDV_SEEN_CAP:
            key = int(nb_dsdv_seen_ids[e,r,bucket])
            if key == packet_id:
                return 1
            if key == 0:
                nb_dsdv_seen_ids[e,r,bucket] = packet_id
                return 0
            bucket = (bucket + 1) % DSDV_SEEN_CAP
            probe += 1
        nb_overflow[e] = wp.uint8(1)
        return 1

    @wp.func
    def _v315_snapshot_hello(nb_active_slot: wp.array2d(dtype=wp.int16),nb_hello_dv_dist: wp.array3d(dtype=wp.int8),nb_hello_dv_hop: wp.array3d(dtype=wp.int8),nb_hello_dv_mask: wp.array3d(dtype=wp.uint32),nb_hello_dv_seq: wp.array3d(dtype=wp.int32),nb_route_dist: wp.array3d(dtype=wp.int8),nb_route_hop: wp.array3d(dtype=wp.int8),nb_route_mask: wp.array3d(dtype=wp.uint32),nb_route_seq: wp.array3d(dtype=wp.int32),nb_state: wp.array2d(dtype=wp.int8), dims: SimDimsV67, e: int, r: int):
        if dims.neighbor82_v377 != 0:
            # The new 82B packet has NO distance-vector entries, no route
            # advertisement, no flooding. DSDV snapshot is intentionally blank.
            return
        if int(nb_state[e,r])==ST_TX and int(nb_active_slot[e,r])<0:
            return
        for d in range(dims.n_radio):
            nb_hello_dv_seq[e, r, d] = nb_route_seq[e, r, d]
            nb_hello_dv_hop[e, r, d] = nb_route_hop[e, r, d]
            nb_hello_dv_dist[e, r, d] = nb_route_dist[e, r, d]
            nb_hello_dv_mask[e, r, d] = nb_route_mask[e, r, d]

    @wp.func
    def _v315_purge_dsdv(nv_0: NV411_v315_purge_dsdv_0,nv_1: NV411_v315_purge_dsdv_1, dims: SimDimsV67, e: int, r: int, t: int):
        """Independent source DSDV purge timer: 0.5s, strict expiry < now.

        Pinned DsdvRoutingTable.purge marks *all routes via the expired next
        hop* infinity and increments each sequence number. Important: unlike
        periodic HELLO, triggered packet must not increment the self-sequence.
        """
        if dims.route_mode != 2 or dims.neighbor82_v377 != 0:
            # Neighbor expiry is checked directly at action/MAC time,
            # with no distance-vector poison or triggered rebroadcast.
            return
        broken = int(0)
        for dst in range(dims.n_radio):
            if dst == r:
                continue
            archived = int(nv_0.dsdv_last_nh[e, r, dst])
            if archived < 0:
                archived = int(nv_0.route_hop[e, r, dst])
            if archived < 0 or int(nv_1.route_seq[e, r, dst]) < 0:
                continue
            if nv_0.route_expiry[e, r, dst] >= t:
                continue
            for k in range(dims.n_radio):
                if k == r:
                    continue
                kh = int(nv_0.dsdv_last_nh[e, r, k])
                if kh < 0:
                    kh = int(nv_0.route_hop[e, r, k])
                if kh == archived and int(nv_1.route_seq[e, r, k]) >= 0:
                    nv_0.route_hop[e, r, k] = wp.int8(-1)
                    nv_0.route_dist[e, r, k] = wp.int8(127)
                    nv_1.route_mask[e, r, k] = wp.uint32(0)
                    nv_0.route_expiry[e, r, k] = t + ROUTE_TTL_US
                    nv_0.dsdv_last_nh[e, r, k] = wp.int8(archived)
                    nv_1.route_seq[e, r, k] = nv_1.route_seq[e, r, k] + 1
            broken = 1
        if broken != 0:
            packet_id = int(nv_0.next_pid[e])
            nv_0.next_pid[e] = packet_id + 1
            _v315_ctrl_enqueue(nv_0.dsdv_control_enqueued,nv_0.dsdv_control_lost,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_count,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_0.hello_pending,nv_0.hello_rng,nv_0.overflow,nv_1.route_seq,nv_1.stats_control_generated_v312,nv_1.tx_arrival_next, dims, e, r, packet_id, 0)
            wp.atomic_add(nv_0.dsdv_trigger_generated, e, 1)

    @wp.func
    def _v312_hello_due(nv_0: NV411_v312_hello_due_0,nv_1: NV411_v312_hello_due_1, dims: SimDimsV67, e: int, r: int, t: int):
        """Only periodic DSDV HELLO increments self-sequence +2.

        UavNetSim Dsdv.detect_broken_link_periodically is a SEPARATE timer,
        so route expiration is intentionally not performed in this function.
        """
        if dims.route_mode == 2:
            if dims.neighbor82_v377 != 0:
                # 2-byte HELLO neighbor sequence, no DSDV routing table
                # payload. Receiver learns ONLY this direct sender.
                nv_0.route_seq[e, r, r] = (nv_0.route_seq[e, r, r] + 1) % 65536
                nv_0.route_hop[e, r, r] = wp.int8(r)
                nv_0.route_dist[e, r, r] = wp.int8(0)
                nv_0.route_expiry[e, r, r] = NEVER_US
                token = int(nv_0.next_pid[e])
                nv_0.next_pid[e] = token + 1
                _v315_ctrl_enqueue(nv_0.dsdv_control_enqueued,nv_0.dsdv_control_lost,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_count,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_0.hello_pending,nv_0.hello_rng,nv_0.overflow,nv_0.route_seq,nv_0.stats_control_generated_v312,nv_1.tx_arrival_next, dims, e, r, -token, 0)
                return
            nv_0.route_seq[e, r, r] = nv_0.route_seq[e, r, r] + 2
            nv_0.route_hop[e, r, r] = wp.int8(r)
            nv_0.route_dist[e, r, r] = wp.int8(0)
            nv_0.route_expiry[e, r, r] = NEVER_US
            packet_id = int(nv_0.next_pid[e])
            nv_0.next_pid[e] = packet_id + 1
            _v315_ctrl_enqueue(nv_0.dsdv_control_enqueued,nv_0.dsdv_control_lost,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_count,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_0.hello_pending,nv_0.hello_rng,nv_0.overflow,nv_0.route_seq,nv_0.stats_control_generated_v312,nv_1.tx_arrival_next, dims, e, r, -packet_id, 0)

    @wp.func
    def _v312_receive_dsdv(nb_dsdv_last_nh: wp.array3d(dtype=wp.int8),nb_hello_dv_dist: wp.array3d(dtype=wp.int8),nb_hello_dv_seq: wp.array3d(dtype=wp.int32),nb_now: wp.array(dtype=wp.int32),nb_route_dist: wp.array3d(dtype=wp.int8),nb_route_expiry: wp.array3d(dtype=wp.int32),nb_route_hop: wp.array3d(dtype=wp.int8),nb_route_mask: wp.array3d(dtype=wp.uint32),nb_route_seq: wp.array3d(dtype=wp.int32), dims: SimDimsV67, e: int, rx: int, tx: int):
        now = nb_now[e]
        exp = now + ROUTE_TTL_US
        for dst in range(dims.n_radio):
            if dst == rx:
                continue
            advertised_seq = nb_hello_dv_seq[e, tx, dst]
            if advertised_seq < 0:
                continue
            advertised_metric = int(nb_hello_dv_dist[e, tx, dst])
            stored_seq = nb_route_seq[e, rx, dst]
            stored_metric = int(nb_route_dist[e, rx, dst])
            # Literal source comparison in DsdvRoutingTable.update_item():
            # newer seq OR equal seq with *advertised* metric < current metric.
            if stored_seq < 0 or advertised_seq > stored_seq or (
                advertised_seq == stored_seq and advertised_metric < stored_metric
            ):
                nb_route_seq[e, rx, dst] = advertised_seq
                nb_dsdv_last_nh[e, rx, dst] = wp.int8(tx)
                candidate = advertised_metric + 1
                if advertised_metric >= 127 or candidate >= 127:
                    nb_route_hop[e, rx, dst] = wp.int8(-1)
                    nb_route_dist[e, rx, dst] = wp.int8(127)
                    nb_route_mask[e, rx, dst] = wp.uint32(0)
                    # DsdvRoutingTable.update_item() refreshes updated_time
                    # even for inf-metric advertisements. Zero used to
                    # re-trigger fake purges on every independent 500ms tick.
                    nb_route_expiry[e, rx, dst] = exp
                else:
                    nb_route_hop[e, rx, dst] = wp.int8(tx)
                    nb_route_dist[e, rx, dst] = wp.int8(candidate)
                    nb_route_mask[e, rx, dst] = (
                        (wp.uint32(1) << wp.uint32(rx)) |
                        (wp.uint32(1) << wp.uint32(tx))
                    )
                    nb_route_expiry[e, rx, dst] = exp

    @wp.func
    def _v312_receive_greedy(nb_hello_active_xyz: wp.array3d(dtype=wp.float32),nb_hello_rx_at_us: wp.array3d(dtype=wp.int32),nb_hello_rx_xyz: wp.array4d(dtype=wp.float32),nb_now: wp.array(dtype=wp.int32),nb_route_dist: wp.array3d(dtype=wp.int8),nb_route_expiry: wp.array3d(dtype=wp.int32),nb_route_hop: wp.array3d(dtype=wp.int8),nb_route_mask: wp.array3d(dtype=wp.uint32),nb_route_xyz: wp.array3d(dtype=wp.float32), dims: SimDimsV67, e: int, rx: int, tx: int):
        now = nb_now[e]
        # Original GreedyHelloPacket carries the source drone.coords,
        # even without optional custom velocity/telemetry 20B.
        nb_hello_rx_at_us[e,rx,tx]=nb_now[e]
        for k in range(3):
            nb_hello_rx_xyz[e, rx, tx, k] = nb_hello_active_xyz[e, tx, k]
        # Original best_neighbor compares destination.coords against own
        # coords and each received neighbor position using Euclidean 3D.
        for dst in range(dims.n_radio):
            if dst == rx:
                continue
            dx = nb_route_xyz[e, rx, 0] - nb_route_xyz[e, dst, 0]
            dy = nb_route_xyz[e, rx, 1] - nb_route_xyz[e, dst, 1]
            dz = nb_route_xyz[e, rx, 2] - nb_route_xyz[e, dst, 2]
            best_sq = dx * dx + dy * dy + dz * dz
            best = int(-1)
            best_exp = int(0)
            for n in range(dims.n_radio):
                if n == rx or nb_hello_rx_at_us[e, rx, n] < 0:
                    continue
                expiry = nb_hello_rx_at_us[e, rx, n] + ROUTE_TTL_US
                if expiry <= now:
                    continue
                vx = nb_hello_rx_xyz[e, rx, n, 0] - nb_route_xyz[e, dst, 0]
                vy = nb_hello_rx_xyz[e, rx, n, 1] - nb_route_xyz[e, dst, 1]
                vz = nb_hello_rx_xyz[e, rx, n, 2] - nb_route_xyz[e, dst, 2]
                dist_sq = vx * vx + vy * vy + vz * vz
                if dist_sq < best_sq:
                    best_sq = dist_sq
                    best = n
                    best_exp = expiry
            if best >= 0:
                nb_route_hop[e, rx, dst] = wp.int8(best)
                # Greedy does not store path hop counts in the upstream table.
                nb_route_dist[e, rx, dst] = wp.int8(1)
                nb_route_mask[e, rx, dst] = (
                    (wp.uint32(1) << wp.uint32(rx)) |
                    (wp.uint32(1) << wp.uint32(best))
                )
                nb_route_expiry[e, rx, dst] = best_exp
            else:
                nb_route_hop[e, rx, dst] = wp.int8(-1)
                nb_route_dist[e, rx, dst] = wp.int8(127)
                nb_route_mask[e, rx, dst] = wp.uint32(0)
                nb_route_expiry[e, rx, dst] = 0

    @wp.func
    def _v377_receive_neighbor_only(nb_hello_active_at_us: wp.array2d(dtype=wp.int32),nb_hello_active_pose: wp.array3d(dtype=wp.float32),nb_hello_dv_seq: wp.array3d(dtype=wp.int32),nb_hello_rx_at_us: wp.array3d(dtype=wp.int32),nb_hello_rx_pose: wp.array4d(dtype=wp.float32),nb_now: wp.array(dtype=wp.int32),nb_radio_alive: wp.array2d(dtype=wp.uint8),nb_route_dist: wp.array3d(dtype=wp.int8),nb_route_expiry: wp.array3d(dtype=wp.int32),nb_route_hop: wp.array3d(dtype=wp.int8),nb_route_mask: wp.array3d(dtype=wp.uint32),nb_route_seq: wp.array3d(dtype=wp.int32), dims: SimDimsV67,
                                    e: int, rx: int, tx: int):
        # Called only after the FULL 82B frame passed PHY decoding.
        # Never read simulator-true geometry or another UAV's route table.
        # No two-hop paths and no implicit receive-time rebroadcast.
        if rx == tx or nb_radio_alive[e,rx] == wp.uint8(0):
            return
        fresh_seq=int(nb_hello_dv_seq[e,tx,tx])
        saved_seq=int(nb_route_seq[e,rx,tx])
        # Only update direct neighbors from a NEW successfully decoded HELLO.
        # Modular uint16 comparison handles 65535->0 wrap without accepting
        # a reordered old frame and extending an obsolete neighbor's TTL.
        # Expired entries may rejoin with sequence reset after a UAV reboot.
        if fresh_seq<0 or fresh_seq>65535:
            return
        if saved_seq>=0 and nb_route_expiry[e,rx,tx]>nb_now[e]:
            distance=(fresh_seq-saved_seq+65536)%65536
            if distance==0 or distance>=32768:
                return
        nb_route_hop[e,rx,tx] = wp.int8(tx)
        nb_route_dist[e,rx,tx] = wp.int8(1)
        nb_route_mask[e,rx,tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
        nb_route_expiry[e,rx,tx] = nb_now[e] + ROUTE_TTL_US
        # Snapshot from the transmitted 82B control field, not live
        # sender state or a DSDV distance-vector advertisement.
        nb_route_seq[e,rx,tx] = wp.int32(fresh_seq)
        if dims.enable_peer_telemetry != 0 and nb_hello_active_at_us[e,tx]>=0:
            nb_hello_rx_at_us[e,rx,tx]=nb_now[e]
            for k in range(4):
                nb_hello_rx_pose[e,rx,tx,k]=nb_hello_active_pose[e,tx,k]
        # V379: no legacy DSDV next-hop bookkeeping for pure Neighbor82.

    @wp.func
    def _v312_handle_hello(nv_0: NV411_v312_handle_hello_0,nv_1: NV411_v312_handle_hello_1,nv_2: NV411_v312_handle_hello_2, dims: SimDimsV67, e: int, rx: int, tx: int):
        if dims.neighbor82_v377 != 0:
            _v377_receive_neighbor_only(nv_0.hello_active_at_us,nv_0.hello_active_pose,nv_1.hello_dv_seq,nv_1.hello_rx_at_us,nv_1.hello_rx_pose,nv_1.now,nv_1.radio_alive,nv_1.route_dist,nv_1.route_expiry,nv_1.route_hop,nv_1.route_mask,nv_1.route_seq,dims,e,rx,tx)
            return
        if dims.route_mode == 2:
            _v312_receive_dsdv(nv_0.dsdv_last_nh,nv_0.hello_dv_dist,nv_1.hello_dv_seq,nv_1.now,nv_1.route_dist,nv_1.route_expiry,nv_1.route_hop,nv_1.route_mask,nv_1.route_seq, dims, e, rx, tx)
            triggered_id = int(nv_0.dsdv_active_trigger_id[e, tx])
            if triggered_id > 0:
                wp.atomic_add(nv_0.dsdv_trigger_rx, e, 1)
                if _v315_seen_trigger(nv_0.dsdv_seen_ids,nv_1.overflow, e, rx, triggered_id) == 0:
                    # Original Dsdv.packet_reception() re-enqueues the SAME
                    # immediate packet ID, using receiver's routing table.
                    _v315_ctrl_enqueue(nv_0.dsdv_control_enqueued,nv_0.dsdv_control_lost,nv_0.dsdv_ctrl_arrival,nv_0.dsdv_ctrl_count,nv_0.dsdv_ctrl_head,nv_0.dsdv_ctrl_ids,nv_1.hello_pending,nv_1.hello_rng,nv_1.overflow,nv_1.route_seq,nv_2.stats_control_generated_v312,nv_2.tx_arrival_next, dims, e, rx, triggered_id, 0)
                    wp.atomic_add(nv_0.dsdv_trigger_rebroadcast, e, 1)
        elif dims.route_mode == 1:
            _v312_receive_greedy(nv_0.hello_active_xyz,nv_1.hello_rx_at_us,nv_1.hello_rx_xyz,nv_1.now,nv_1.route_dist,nv_1.route_expiry,nv_1.route_hop,nv_1.route_mask,nv_1.route_xyz, dims, e, rx, tx)

    @wp.kernel
    def v312_inject_decoded_hello_test(
        s: NetworkBuffersV67, dims: SimDimsV67, rx: int, tx: int,
    ):
        """Test-only controlled PHY-success oracle; does not send a real packet."""
        e = wp.tid()
        _v312_handle_hello(NV411_v312_handle_hello_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist),NV411_v312_handle_hello_1(hello_dv_seq=s.hello_dv_seq,hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz),NV411_v312_handle_hello_2(stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next), dims, e, rx, tx)
