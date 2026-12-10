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

from zhang_xue.gpu.state_v67 import HAS_WARP, NEVER_US, ROUTE_TTL_US, DSDV_PURGE_US, DSDV_CTRL_CAP, DSDV_SEEN_CAP, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, NetworkBuffersV67, SimDimsV67, wp
from zhang_xue.gpu.kernels.mac_rng_v251 import mac_next_state_v251, mac_draw_v251

if HAS_WARP:

    @wp.func
    def _v315_ctrl_enqueue(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, token: int, forwarded_ch: int):
        """Exact generated-packet FIFO until bounded capacity; overflow FAILS closed.

        token < 0 means periodic HELLO; token > 0 means forwarded or
        freshly-triggered DSDV 'immediate' HELLO with preserved packet ID.
        UavNetSim's source HELLO queue is unbounded; this CUDA queue
        reserves 200 entries (matching source DATA max_queue_size, NOT a
        claim of unbounded parity). Explicit overflow remains fail-closed.
        """
        count = int(s.dsdv_ctrl_count[e, r])
        if count >= DSDV_CTRL_CAP:
            s.overflow[e] = wp.uint8(1)
            wp.atomic_add(s.dsdv_control_lost, e, 1)
            return
        tail = (int(s.dsdv_ctrl_head[e, r]) + count) % DSDV_CTRL_CAP
        s.dsdv_ctrl_ids[e, r, tail] = token
        s.dsdv_ctrl_ids[e,r,tail+2*DSDV_CTRL_CAP] = s.route_seq[e,r,r] if dims.neighbor82_v377 != 0 else -1
        s.dsdv_ctrl_arrival[e, r, tail] = s.tx_arrival_next[e, r]
        s.tx_arrival_next[e, r] += 1
        if dims.source_multichannel == 0:
            s.dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(1)
        elif forwarded_ch > 0:
            # Reserved for exact packet-channel replay in isolated tests.
            # V323 active DSDV generated/forwarded HELLO always uses a NEW channel draw.
            s.dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(forwarded_ch)
        else:
            st = mac_next_state_v251(s.hello_rng[e,r+dims.n_radio])
            s.hello_rng[e,r+dims.n_radio] = st
            idx = int(mac_draw_v251(st) % wp.uint32(3))
            s.dsdv_ctrl_ids[e,r,tail + DSDV_CTRL_CAP] = wp.int32(SOURCE_CH_0 if idx == 0 else (SOURCE_CH_1 if idx == 1 else SOURCE_CH_2))
        s.dsdv_ctrl_count[e, r] = wp.uint8(count + 1)
        s.hello_pending[e, r] = wp.uint8(1)
        wp.atomic_add(s.dsdv_control_enqueued, e, 1)
        wp.atomic_add(s.stats_control_generated_v312, e, 1)

    @wp.func
    def _v315_ctrl_pop(s: NetworkBuffersV67, e: int, r: int) -> int:
        count = int(s.dsdv_ctrl_count[e, r])
        if count <= 0:
            s.overflow[e] = wp.uint8(1)
            return 0
        head = int(s.dsdv_ctrl_head[e, r])
        token = s.dsdv_ctrl_ids[e, r, head]
        s.dsdv_ctrl_ids[e, r, head] = 0
        s.dsdv_ctrl_head[e, r] = wp.uint8((head + 1) % DSDV_CTRL_CAP)
        s.dsdv_ctrl_count[e, r] = wp.uint8(count - 1)
        s.hello_pending[e, r] = wp.uint8(1 if count > 1 else 0)
        return token

    @wp.func
    def _v315_seen_trigger(s: NetworkBuffersV67, e: int, r: int, packet_id: int) -> int:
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
            key = int(s.dsdv_seen_ids[e,r,bucket])
            if key == packet_id:
                return 1
            if key == 0:
                s.dsdv_seen_ids[e,r,bucket] = packet_id
                return 0
            bucket = (bucket + 1) % DSDV_SEEN_CAP
            probe += 1
        s.overflow[e] = wp.uint8(1)
        return 1

    @wp.func
    def _v315_snapshot_hello(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int):
        if dims.neighbor82_v377 != 0:
            # The new 82B packet has NO distance-vector entries, no route
            # advertisement, no flooding. DSDV snapshot is intentionally blank.
            return
        for d in range(dims.n_radio):
            s.hello_dv_seq[e, r, d] = s.route_seq[e, r, d]
            s.hello_dv_hop[e, r, d] = s.route_hop[e, r, d]
            s.hello_dv_dist[e, r, d] = s.route_dist[e, r, d]
            s.hello_dv_mask[e, r, d] = s.route_mask[e, r, d]

    @wp.func
    def _v315_purge_dsdv(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, t: int):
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
            archived = int(s.dsdv_last_nh[e, r, dst])
            if archived < 0:
                archived = int(s.route_hop[e, r, dst])
            if archived < 0 or int(s.route_seq[e, r, dst]) < 0:
                continue
            if s.route_expiry[e, r, dst] >= t:
                continue
            for k in range(dims.n_radio):
                if k == r:
                    continue
                kh = int(s.dsdv_last_nh[e, r, k])
                if kh < 0:
                    kh = int(s.route_hop[e, r, k])
                if kh == archived and int(s.route_seq[e, r, k]) >= 0:
                    s.route_hop[e, r, k] = wp.int8(-1)
                    s.route_dist[e, r, k] = wp.int8(127)
                    s.route_mask[e, r, k] = wp.uint32(0)
                    s.route_expiry[e, r, k] = t + ROUTE_TTL_US
                    s.dsdv_last_nh[e, r, k] = wp.int8(archived)
                    s.route_seq[e, r, k] = s.route_seq[e, r, k] + 1
            broken = 1
        if broken != 0:
            packet_id = int(s.next_pid[e])
            s.next_pid[e] = packet_id + 1
            _v315_snapshot_hello(s, dims, e, r)
            _v315_ctrl_enqueue(s, dims, e, r, packet_id, 0)
            wp.atomic_add(s.dsdv_trigger_generated, e, 1)

    @wp.func
    def _v312_hello_due(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, t: int):
        """Only periodic DSDV HELLO increments self-sequence +2.

        UavNetSim Dsdv.detect_broken_link_periodically is a SEPARATE timer,
        so route expiration is intentionally not performed in this function.
        """
        if dims.route_mode == 2:
            if dims.neighbor82_v377 != 0:
                # 2-byte HELLO neighbor sequence, no DSDV routing table
                # payload. Receiver learns ONLY this direct sender.
                s.route_seq[e, r, r] = (s.route_seq[e, r, r] + 1) % 65536
                s.route_hop[e, r, r] = wp.int8(r)
                s.route_dist[e, r, r] = wp.int8(0)
                s.route_expiry[e, r, r] = NEVER_US
                token = int(s.next_pid[e])
                s.next_pid[e] = token + 1
                _v315_ctrl_enqueue(s, dims, e, r, -token, 0)
                return
            s.route_seq[e, r, r] = s.route_seq[e, r, r] + 2
            s.route_hop[e, r, r] = wp.int8(r)
            s.route_dist[e, r, r] = wp.int8(0)
            s.route_expiry[e, r, r] = NEVER_US
            _v315_snapshot_hello(s, dims, e, r)
            packet_id = int(s.next_pid[e])
            s.next_pid[e] = packet_id + 1
            _v315_ctrl_enqueue(s, dims, e, r, -packet_id, 0)

    @wp.func
    def _v312_receive_dsdv(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
        now = s.now[e]
        exp = now + ROUTE_TTL_US
        for dst in range(dims.n_radio):
            if dst == rx:
                continue
            advertised_seq = s.hello_dv_seq[e, tx, dst]
            if advertised_seq < 0:
                continue
            advertised_metric = int(s.hello_dv_dist[e, tx, dst])
            stored_seq = s.route_seq[e, rx, dst]
            stored_metric = int(s.route_dist[e, rx, dst])
            # Literal source comparison in DsdvRoutingTable.update_item():
            # newer seq OR equal seq with *advertised* metric < current metric.
            if stored_seq < 0 or advertised_seq > stored_seq or (
                advertised_seq == stored_seq and advertised_metric < stored_metric
            ):
                s.route_seq[e, rx, dst] = advertised_seq
                s.dsdv_last_nh[e, rx, dst] = wp.int8(tx)
                candidate = advertised_metric + 1
                if advertised_metric >= 127 or candidate > dims.max_hops:
                    s.route_hop[e, rx, dst] = wp.int8(-1)
                    s.route_dist[e, rx, dst] = wp.int8(127)
                    s.route_mask[e, rx, dst] = wp.uint32(0)
                    # DsdvRoutingTable.update_item() refreshes updated_time
                    # even for inf-metric advertisements. Zero used to
                    # re-trigger fake purges on every independent 500ms tick.
                    s.route_expiry[e, rx, dst] = exp
                else:
                    s.route_hop[e, rx, dst] = wp.int8(tx)
                    s.route_dist[e, rx, dst] = wp.int8(candidate)
                    s.route_mask[e, rx, dst] = (
                        (wp.uint32(1) << wp.uint32(rx)) |
                        (wp.uint32(1) << wp.uint32(tx))
                    )
                    s.route_expiry[e, rx, dst] = exp

    @wp.func
    def _v312_receive_greedy(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
        now = s.now[e]
        # Original GreedyHelloPacket carries the source drone.coords,
        # even without optional custom velocity/telemetry 20B.
        s.hello_rx_at_us[e, rx, tx] = s.hello_active_at_us[e, tx]
        for k in range(3):
            s.hello_rx_xyz[e, rx, tx, k] = s.hello_active_xyz[e, tx, k]
        # Original best_neighbor compares destination.coords against own
        # coords and each received neighbor position using Euclidean 3D.
        for dst in range(dims.n_radio):
            if dst == rx:
                continue
            dx = s.route_xyz[e, rx, 0] - s.route_xyz[e, dst, 0]
            dy = s.route_xyz[e, rx, 1] - s.route_xyz[e, dst, 1]
            dz = s.route_xyz[e, rx, 2] - s.route_xyz[e, dst, 2]
            best_sq = dx * dx + dy * dy + dz * dz
            best = int(-1)
            best_exp = int(0)
            for n in range(dims.n_radio):
                if n == rx or s.hello_rx_at_us[e, rx, n] < 0:
                    continue
                expiry = s.hello_rx_at_us[e, rx, n] + ROUTE_TTL_US
                if expiry <= now:
                    continue
                vx = s.hello_rx_xyz[e, rx, n, 0] - s.route_xyz[e, dst, 0]
                vy = s.hello_rx_xyz[e, rx, n, 1] - s.route_xyz[e, dst, 1]
                vz = s.hello_rx_xyz[e, rx, n, 2] - s.route_xyz[e, dst, 2]
                dist_sq = vx * vx + vy * vy + vz * vz
                if dist_sq < best_sq:
                    best_sq = dist_sq
                    best = n
                    best_exp = expiry
            if best >= 0:
                s.route_hop[e, rx, dst] = wp.int8(best)
                # Greedy does not store path hop counts in the upstream table.
                s.route_dist[e, rx, dst] = wp.int8(1)
                s.route_mask[e, rx, dst] = (
                    (wp.uint32(1) << wp.uint32(rx)) |
                    (wp.uint32(1) << wp.uint32(best))
                )
                s.route_expiry[e, rx, dst] = best_exp
            else:
                s.route_hop[e, rx, dst] = wp.int8(-1)
                s.route_dist[e, rx, dst] = wp.int8(127)
                s.route_mask[e, rx, dst] = wp.uint32(0)
                s.route_expiry[e, rx, dst] = 0

    @wp.func
    def _v377_receive_neighbor_only(s: NetworkBuffersV67, dims: SimDimsV67,
                                    e: int, rx: int, tx: int):
        # Called only after the FULL 82B frame passed PHY decoding.
        # Never read simulator-true geometry or another UAV's route table.
        # No two-hop paths and no implicit receive-time rebroadcast.
        if rx == tx or s.radio_alive[e,rx] == wp.uint8(0):
            return
        fresh_seq=int(s.hello_dv_seq[e,tx,tx])
        saved_seq=int(s.route_seq[e,rx,tx])
        # Only update direct neighbors from a NEW successfully decoded HELLO.
        # Modular uint16 comparison handles 65535->0 wrap without accepting
        # a reordered old frame and extending an obsolete neighbor's TTL.
        # Expired entries may rejoin with sequence reset after a UAV reboot.
        if fresh_seq<0 or fresh_seq>65535:
            return
        if saved_seq>=0 and s.route_expiry[e,rx,tx]>s.now[e]:
            distance=(fresh_seq-saved_seq+65536)%65536
            if distance==0 or distance>=32768:
                return
        s.route_hop[e,rx,tx] = wp.int8(tx)
        s.route_dist[e,rx,tx] = wp.int8(1)
        s.route_mask[e,rx,tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
        s.route_expiry[e,rx,tx] = s.now[e] + ROUTE_TTL_US
        # Snapshot from the transmitted 82B control field, not live
        # sender state or a DSDV distance-vector advertisement.
        s.route_seq[e,rx,tx] = wp.int32(fresh_seq)
        if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e,tx]>=0:
            s.hello_rx_at_us[e,rx,tx]=s.hello_active_at_us[e,tx]
            for k in range(4):
                s.hello_rx_pose[e,rx,tx,k]=s.hello_active_pose[e,tx,k]
        # V379: no legacy DSDV next-hop bookkeeping for pure Neighbor82.

    @wp.func
    def _v312_handle_hello(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
        if dims.neighbor82_v377 != 0:
            _v377_receive_neighbor_only(s,dims,e,rx,tx)
            return
        if dims.route_mode == 2:
            _v312_receive_dsdv(s, dims, e, rx, tx)
            triggered_id = int(s.dsdv_active_trigger_id[e, tx])
            if triggered_id > 0:
                wp.atomic_add(s.dsdv_trigger_rx, e, 1)
                if _v315_seen_trigger(s, e, rx, triggered_id) == 0:
                    # Original Dsdv.packet_reception() re-enqueues the SAME
                    # immediate packet ID, using receiver's routing table.
                    _v315_snapshot_hello(s, dims, e, rx)
                    _v315_ctrl_enqueue(s, dims, e, rx, triggered_id, 0)
                    wp.atomic_add(s.dsdv_trigger_rebroadcast, e, 1)
        elif dims.route_mode == 1:
            _v312_receive_greedy(s, dims, e, rx, tx)

    @wp.kernel
    def v312_inject_decoded_hello_test(
        s: NetworkBuffersV67, dims: SimDimsV67, rx: int, tx: int,
    ):
        """Test-only controlled PHY-success oracle; does not send a real packet."""
        e = wp.tid()
        _v312_handle_hello(s, dims, e, rx, tx)
