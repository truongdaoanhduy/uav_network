"""Live direct-GCS cohorts for Neighbor82 reset censoring, not source DSDV."""
from .state_v67 import HAS_WARP,wp,PKT_DATA,ST_TX

if HAS_WARP:
    @wp.func
    def count_live_gcs_v414(q_used:wp.array3d(dtype=wp.uint8),
        q_type:wp.array3d(dtype=wp.uint8),q_src:wp.array3d(dtype=wp.int8),
        q_dst:wp.array3d(dtype=wp.int8),q_seq:wp.array3d(dtype=wp.int32),
        q_expiry:wp.array3d(dtype=wp.int32),radio_alive:wp.array2d(dtype=wp.uint8),
        cohort_seq:wp.array3d(dtype=wp.int32),now:wp.array(dtype=wp.int32),
        state:wp.array2d(dtype=wp.int8),active_slot:wp.array2d(dtype=wp.int16),deadline:wp.array2d(dtype=wp.int32),
        e:int,n_uav:int,gcs:int)->int:
        count=int(0)
        # Count packet identities, including custody at a relay, once.
        # A past transmission attempt alone does not prove a live copy.
        for origin in range(n_uav):
            for k in range(cohort_seq.shape[2]):
                seq=cohort_seq[e,origin,k]
                if seq<=0:continue
                found=int(0)
                for radio in range(n_uav):
                    if radio_alive[e,radio]==wp.uint8(0):continue
                    for slot in range(q_used.shape[2]):
                        if (q_used[e,radio,slot]==wp.uint8(0) or
                            int(q_type[e,radio,slot])!=PKT_DATA or
                            int(q_src[e,radio,slot])!=origin or
                            int(q_dst[e,radio,slot])!=gcs or q_seq[e,radio,slot]!=seq):continue
                        inflight=(int(state[e,radio])==ST_TX and
                            int(active_slot[e,radio])==slot and deadline[e,radio]>now[e])
                        if q_expiry[e,radio,slot]>now[e] or inflight:
                            found=1
                            break
                    if found!=0:break
                count+=found
        return count

    @wp.kernel
    def read_live_gcs_v414(q_used:wp.array3d(dtype=wp.uint8),
        q_type:wp.array3d(dtype=wp.uint8),q_src:wp.array3d(dtype=wp.int8),
        q_dst:wp.array3d(dtype=wp.int8),q_seq:wp.array3d(dtype=wp.int32),
        q_expiry:wp.array3d(dtype=wp.int32),radio_alive:wp.array2d(dtype=wp.uint8),
        cohort_seq:wp.array3d(dtype=wp.int32),now:wp.array(dtype=wp.int32),
        state:wp.array2d(dtype=wp.int8),active_slot:wp.array2d(dtype=wp.int16),deadline:wp.array2d(dtype=wp.int32),
        out:wp.array(dtype=wp.int32),n_uav:int,gcs:int):
        e=wp.tid()
        out[e]=count_live_gcs_v414(q_used,q_type,q_src,q_dst,q_seq,q_expiry,
                                  radio_alive,cohort_seq,now,state,active_slot,deadline,e,n_uav,gcs)


if HAS_WARP:
    @wp.kernel
    def expired_cohort_seq_v414(seq:wp.array3d(dtype=wp.int32),
        expiry:wp.array3d(dtype=wp.int32),now:wp.array(dtype=wp.int32),
        out:wp.array3d(dtype=wp.int32)):
        e,u,k=wp.tid()
        out[e,u,k]=seq[e,u,k] if expiry[e,u,k]<=now[e] else 0


def live_gcs_counts_v414(net, *, expired_only=False):
    """Derived scratch only; original expiry remains immutable packet identity."""
    if not hasattr(net,'_live_gcs_scratch_v414'):
        net._live_gcs_scratch_v414=wp.zeros(net.envs,dtype=wp.int32,device=net.device)
    keys=('q_used','q_type','q_src','q_dst','q_seq','q_expiry','radio_alive','pdr_seq_v308','now','state','active_slot','deadline')
    args=[net.data[k] for k in keys]
    if expired_only:
        if not hasattr(net,'_expired_cohort_scratch_v414'):
            net._expired_cohort_scratch_v414=wp.empty_like(net.data['pdr_seq_v308'])
        seq=net._expired_cohort_scratch_v414
        wp.launch(expired_cohort_seq_v414,seq.shape,[net.data['pdr_seq_v308'],
            net.data['pdr_expiry_v308'],net.data['now'],seq],device=net.device)
        args[7]=seq
    args += [net._live_gcs_scratch_v414,int(net.dims.n_uav),int(net.dims.gcs_id)]
    wp.launch(read_live_gcs_v414,net.envs,args,device=net.device)
    return net._live_gcs_scratch_v414


def live_gcs_counts_numpy_v420(net, *, expired_only=False):
    """Host-only mirror for adapters exposing .numpy() without a Warp device."""
    import numpy as np
    keys=('q_used','q_type','q_src','q_dst','q_seq','q_expiry','radio_alive',
          'pdr_seq_v308','pdr_expiry_v308','now','state','active_slot','deadline')
    a={key:net.data[key].numpy() for key in keys}
    uavs=int(net.dims.n_uav)
    result=np.zeros(len(a['now']),dtype=np.int32)
    for e,now in enumerate(a['now']):
        for origin in range(uavs):
            for bucket,seq in enumerate(a['pdr_seq_v308'][e,origin]):
                if seq<=0 or (expired_only and a['pdr_expiry_v308'][e,origin,bucket]>now):continue
                for radio in range(uavs):
                    if not a['radio_alive'][e,radio]:continue
                    slots=np.arange(a['q_used'].shape[2])
                    inflight=((a['state'][e,radio]==ST_TX) &
                        (a['active_slot'][e,radio]==slots) & (a['deadline'][e,radio]>now))
                    matching=(a['q_used'][e,radio]!=0) & (a['q_type'][e,radio]==PKT_DATA)
                    matching &= (a['q_src'][e,radio]==origin) & (a['q_dst'][e,radio]==net.dims.gcs_id)
                    matching &= (a['q_seq'][e,radio]==seq) & ((a['q_expiry'][e,radio,:len(slots)]>now) | inflight)
                    if np.any(matching):
                        result[e]+=1
                        break
    return result
