"""V341 opt-in 8-way application destination masking/validation/resolve.

Actions: SILENT=0, peer UAV IDs (0..5) as actions 1..6, GCS=7. Per-node
allowed recipients require an unexpired successfully decoded HELLO, DSDV
route, dirty evidence and non-blackout action mask. No oracle XY positions.
Even a manually forced invalid/unseen recipient cannot reach injection.
The base V80 compact3 path remains byte-for-byte unchanged when unused.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,NetworkBuffersV67,SimDimsV67,ROUTE_TTL_US,wp

if HAS_WARP:
    @wp.func
    def _peer_allowed_v341(s:NetworkBuffersV67,d:SimDimsV67,
                           e:int,u:int,peer:int,
                           action_mask:wp.array3d(dtype=wp.uint8))->bool:
        if peer==u or peer<0 or peer>=d.n_uav or d.enable_peer==0:
            return False
        if action_mask[e,u,2]==wp.uint8(0) or s.radio_alive[e,u]==wp.uint8(0):
            return False
        sent_at=int(s.hello_rx_at_us[e,u,peer])
        if sent_at<0 or s.now[e]<sent_at or s.now[e]-sent_at>=ROUTE_TTL_US:
            return False
        if s.dirty_dest[e,u,peer]==wp.uint8(0):
            return False
        if int(s.route_hop[e,u,peer])<0 or s.route_expiry[e,u,peer]<=s.now[e]:
            return False
        hops=int(s.route_dist[e,u,peer])
        return hops>0 and hops<=d.max_hops

    @wp.kernel
    def mask_recipient8_v341(s:NetworkBuffersV67,d:SimDimsV67,
                            source_action_mask:wp.array3d(dtype=wp.uint8),
                            valid:wp.array3d(dtype=wp.uint8)):
        e,u=wp.tid()
        valid[e,u,0]=wp.uint8(1)
        for p in range(d.n_uav):
            valid[e,u,p+1]=wp.uint8(1) if _peer_allowed_v341(s,d,e,u,p,source_action_mask) else wp.uint8(0)
        g=d.gcs_id
        gcs_ok=(source_action_mask[e,u,1]!=wp.uint8(0) and
            s.dirty_dest[e,u,g]!=wp.uint8(0) and
            int(s.route_hop[e,u,g])>=0 and s.route_expiry[e,u,g]>s.now[e] and
            s.radio_alive[e,u]!=wp.uint8(0))
        valid[e,u,d.n_uav+1]=wp.uint8(1) if gcs_ok else wp.uint8(0)

    @wp.kernel
    def validate_recipient8_v341(action:wp.array3d(dtype=wp.float32),
                                discrete:wp.array2d(dtype=wp.int32),
                                failed:wp.array(dtype=wp.uint8),
                                reason:wp.array(dtype=wp.uint8),
                                done:wp.array(dtype=wp.uint8),
                                blocked:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        if done[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            blocked[e]=wp.uint8(1)
            return
        reason[e]=wp.uint8(0)
        for u in range(discrete.shape[1]):
            code=discrete[e,u]
            if (not wp.isfinite(action[e,u,0]) or not wp.isfinite(action[e,u,1]) or
                code<0 or code>discrete.shape[1]+1):
                failed[e]=wp.uint8(1)
                reason[e]=reason[e] | wp.uint8(16)
        blocked[e]=failed[e]

    @wp.kernel
    def resolve_recipient8_v341(s:NetworkBuffersV67,d:SimDimsV67,
                                actions:wp.array2d(dtype=wp.int32),
                                dest_out:wp.array2d(dtype=wp.int32),
                                failed:wp.array(dtype=wp.uint8),
                                source_action_mask:wp.array3d(dtype=wp.uint8)):
        e,u=wp.tid()
        dest_out[e,u]=-1
        if failed[e]!=wp.uint8(0):
            return
        code=int(actions[e,u])
        if code==0 or s.radio_alive[e,u]==wp.uint8(0):
            return
        if code==d.n_uav+1:
            g=d.gcs_id
            # Count every dirty GCS request, whether the link is admitted
            # or masked; admitted/PHY-offered/delivered remain separate stats.
            if s.dirty_dest[e,u,g]!=wp.uint8(0):
                wp.atomic_add(s.pdr_gcs_requested,e,1)
            if (source_action_mask[e,u,1]!=wp.uint8(0) and
                s.dirty_dest[e,u,g]!=wp.uint8(0) and
                int(s.route_hop[e,u,g])>=0 and s.route_expiry[e,u,g]>s.now[e]):
                dest_out[e,u]=g
            return
        peer=code-1
        if _peer_allowed_v341(s,d,e,u,peer,source_action_mask):
            dest_out[e,u]=peer
