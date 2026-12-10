import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.events_v67 import _select_routable_slot_v67

@wp.kernel
def discover_between_polls(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    s.route_expiry[0,0,1]=0
    _qpush_v67(s,d,0,0,PKT_DATA,1,0,1,1,10000000,wp.uint32(1),0,0)
    first=_select_routable_slot_v67(s,d,0,0,1)
    s.route_expiry[0,0,1]=1000000
    s.route_hop[0,0,1]=wp.int8(1)
    out[0]=_select_routable_slot_v67(s,d,0,0,10000)
    out[1]=first

@pytest.mark.parametrize('neighbor',[False,True])
def test_neighbor82_direct_link_does_not_inherit_dsdv_waiting_delay(neighbor):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',
        routing_profile='neighbor82' if neighbor else 'dsdv',neighbor82_v377=neighbor,enable_peer_telemetry=neighbor)
    out=wp.zeros(2,dtype=wp.int32,device='cpu')
    wp.launch(discover_between_polls,1,inputs=[n.state,n.dims,out],device='cpu')
    assert out.numpy().tolist()==([0,-1] if neighbor else [-1,-1])
