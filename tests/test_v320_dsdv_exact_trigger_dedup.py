"""Full-episode exact DSDV immediate HELLO ID tracking (no rolling-ring eviction)."""
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,DSDV_SEEN_CAP
from zhang_xue.gpu.kernels.routing_v312 import _v315_seen_trigger
@wp.kernel
def check_300_unique_and_repeated(s:NetworkBuffersV67, result:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    count_new=int(0)
    count_false_duplicate=int(0)
    for j in range(300):
        if _v315_seen_trigger(s.dsdv_seen_ids,s.overflow,e,0,j+1)==0:
            count_new+=1
        else:
            count_false_duplicate+=1
    result[e,0]=count_new
    result[e,1]=count_false_duplicate
    result[e,2]=_v315_seen_trigger(s.dsdv_seen_ids,s.overflow,e,0,1)
    result[e,3]=_v315_seen_trigger(s.dsdv_seen_ids,s.overflow,e,0,1025)
    result[e,4]=_v315_seen_trigger(s.dsdv_seen_ids,s.overflow,e,0,1025)
    result[e,5]=int(s.overflow[e])
@wp.kernel
def check_real_capacity_fail_closed(s:NetworkBuffersV67, result:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    for i in range(DSDV_SEEN_CAP):
        s.dsdv_seen_ids[e,0,i]=i+1
    result[e,0]=_v315_seen_trigger(s.dsdv_seen_ids,s.overflow,e,0,DSDV_SEEN_CAP+1)
    result[e,1]=int(s.overflow[e])

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_dsdv_seen_all_unique_over_legacy_64_and_retains_first_id(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA absent')
    assert DSDV_SEEN_CAP>=300
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,routing_profile='dsdv')
    z=wp.zeros((1,6),dtype=wp.int32,device=device)
    wp.launch(check_300_unique_and_repeated,dim=1,inputs=[n.state,z],device=device)
    x=z.numpy()[0].tolist()
    assert x==[300,0,1,0,1,0],x

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_at_capacity_fail_closed_never_evicts_original_packet_id(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA absent')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,routing_profile='dsdv')
    z=wp.zeros((1,2),dtype=wp.int32,device=device)
    wp.launch(check_real_capacity_fail_closed,dim=1,inputs=[n.state,z],device=device)
    assert z.numpy()[0].tolist()==[1,1]
