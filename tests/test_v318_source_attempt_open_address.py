"""V318 exact *live* UavNetSim packet retry identity, collision-safe in bounded Warp map."""
import copy
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SOURCE_ATTEMPT_CAP
from zhang_xue.gpu.kernels.mac_v67 import _source_attempt_bucket_v318

@wp.kernel
def _check_live_attempt_map(s: NetworkBuffersV67, data: wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    r=0
    origin=0
    due=10_000_000
    a=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,1,100)
    s.source_attempt_key[e,r,origin,a]=1
    s.source_attempt_expiry[e,r,origin,a]=due
    s.source_attempt_count[e,r,origin,a]=wp.uint8(3)
    # 513 collides with 1 modulo 512. The original modulo scheme would
    # trigger a spurious overflow. Open addressing must retain both.
    b=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,513,100)
    s.source_attempt_key[e,r,origin,b]=513
    s.source_attempt_expiry[e,r,origin,b]=due
    s.source_attempt_count[e,r,origin,b]=wp.uint8(1)
    a_again=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,1,200)
    b_again=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,513,200)
    data[e,0]=a
    data[e,1]=b
    data[e,2]=a_again
    data[e,3]=b_again
    data[e,4]=int(s.source_attempt_count[e,r,origin,a_again])
    data[e,5]=int(s.source_attempt_count[e,r,origin,b_again])
    # Expired slot may be reused without displacing the still-live second key.
    s.source_attempt_expiry[e,r,origin,a]=150
    c=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,1025,200)
    data[e,6]=c
    data[e,7]=_source_attempt_bucket_v318(s.source_attempt_expiry,s.source_attempt_key,e,r,origin,513,200)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_two_live_packet_ids_same_hash_and_expired_reuse(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    assert SOURCE_ATTEMPT_CAP==512
    net=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=1,grid_w=2,q_cap=8,device=device,routing_profile="dsdv")
    data=wp.zeros((1,8),dtype=wp.int32,device=device)
    wp.launch(_check_live_attempt_map,dim=1,inputs=[net.state,data],device=device)
    q=[int(x) for x in data.numpy()[0]]
    assert q[0]!=q[1],q
    assert q[0]==q[2],q
    assert q[1]==q[3]==q[7],q
    assert q[4:6]==[3,1],q
    assert q[6]==q[0],q

def test_original_source_copy_shares_packet_attempt_dict():
    # Original Packet has a dict and copy.copy() preserves reference to it.
    class P:
        number_retransmission_attempt={0:0}
    a=P()
    b=copy.copy(a)
    a.number_retransmission_attempt[0]=3
    assert b.number_retransmission_attempt[0]==3
