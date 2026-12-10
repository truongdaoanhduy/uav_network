"""Custom E2E ACK must not vanish silently behind a full DATA queue."""
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK
from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67


@wp.kernel
def _push_data_and_ack(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32),active: int):
    e=wp.tid()
    a=_qpush_v67(s,d,e,0,PKT_DATA,101,0,1,1,9_000_000,wp.uint32(1),0,0)
    b=_qpush_v67(s,d,e,0,PKT_DATA,102,0,1,2,9_000_000,wp.uint32(1),0,0)
    if active!=0:
        s.active_slot[e,0]=wp.int16(a)
    c=_qpush_v67(s,d,e,0,PKT_E2E_ACK,103,0,1,3,9_000_000,wp.uint32(1),0,0)
    out[e]=c


def _case(q_cap=2,active=False,neighbor82=True):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=q_cap,device='cpu',
        routing_profile='neighbor82' if neighbor82 else 'dsdv',neighbor82_v377=neighbor82,
        enable_peer_telemetry=neighbor82)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(_push_data_and_ack,dim=1,inputs=[net.state,net.dims,out,int(active)],device='cpu')
    s=net.data
    cnt=int(s['q_count'].numpy()[0,0]);idx=s['q_order'].numpy()[0,0,:cnt]
    seqs=[int(s['q_seq'].numpy()[0,0,int(p)]) for p in idx]
    kinds=[int(s['q_type'].numpy()[0,0,int(p)]) for p in idx]
    return (int(out.numpy()[0]),seqs,kinds,int(s['stats_drop'].numpy()[0]),int(s['active_slot'].numpy()[0,0]))


def test_v3_c18_priority_e2e_ack_can_evict_nonactive_data_only():
    new,seqs,kinds,drops,active=_case()
    assert new>=0
    assert 3 in seqs and PKT_E2E_ACK in kinds
    assert len(seqs)==2 and drops==1


def test_v3_c18_active_data_is_not_evicted_for_ack():
    new,seqs,kinds,drops,active=_case(active=True)
    assert new>=0 and 1 in seqs and 3 in seqs and 2 not in seqs
    assert active>=0 and drops==1


def test_v3_c18_full_one_slot_active_queue_rejects_ack_without_corruption():
    new,seqs,kinds,drops,active=_case(q_cap=1,active=True)
    assert new==-1 and seqs==[1] and kinds==[PKT_DATA]
    assert active>=0 and drops==2  # second DATA + custom ACK failed


def test_legacy_dsdv_remains_unmodified_and_drops_full_queue_ack():
    new,seqs,kinds,drops,active=_case(neighbor82=False)
    assert new==-1 and seqs==[1,2] and kinds==[PKT_DATA,PKT_DATA]
    assert drops==1
