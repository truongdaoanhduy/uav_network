"""ACK can evict queued DATA behind a contending head safely, including GCS."""
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK,ST_DIFS,ST_BACKOFF,ST_SIFS
from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67


@wp.kernel
def full_contending(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32),state:int,r:int):
    e=wp.tid()
    a=_qpush_v67(s,d,e,r,PKT_DATA,20,r,0,1,9_000_000,wp.uint32(1),0,0)
    b=_qpush_v67(s,d,e,r,PKT_DATA,21,r,0,2,9_000_000,wp.uint32(1),0,0)
    s.state[e,r]=wp.int8(state)
    s.active_slot[e,r]=wp.int16(-1)
    s.backoff_rem[e,r]=11
    out[e]=_qpush_v67(s,d,e,r,PKT_E2E_ACK,22,r,0,3,9_000_000,wp.uint32(1),0,0)


def _case(state,radio=0,q_cap=2):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=q_cap,device='cpu',
         routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(full_contending,dim=1,inputs=[n.state,n.dims,out,int(state),int(radio)],device='cpu')
    s=n.data;num=int(s['q_count'].numpy()[0,radio])
    ids=[int(s['q_seq'].numpy()[0,radio,int(k)]) for k in s['q_order'].numpy()[0,radio,:num]]
    return int(out.numpy()[0]),ids,int(s['backoff_rem'].numpy()[0,radio])


def test_difs_backoff_keep_active_head_and_accept_ack_at_tail():
    for st in (ST_DIFS,ST_BACKOFF):
        for radio in (0,2):
            idx,seq,backoff=_case(st,radio)
            assert idx>=0 and seq==[1,3] and backoff==11,(st,radio,idx,seq,backoff)


def test_single_head_difs_backoff_is_protected_no_ack_eviction():
    for st in (ST_DIFS,ST_BACKOFF,ST_SIFS):
        idx,seq,backoff=_case(st,0,q_cap=1)
        assert idx==-1 and seq==[1]
