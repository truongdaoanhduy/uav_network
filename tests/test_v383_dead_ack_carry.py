import pytest
import warp as wp
from zhang_xue.gpu.kernels.events_v67 import _v316_direct_ack_airtime_carry
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@wp.kernel
def probe(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=60
    s.direct_ack_end[e,0]=120
    out[e]=_v316_direct_ack_airtime_carry(s.direct_ack_end,s.now,s.radio_alive,d,e,0)

@pytest.mark.parametrize('alive,expected',[(0,0),(1,60)])
def test_dead_radio_has_no_carried_ack_airtime(alive,expected):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,routing_profile='dsdv',device='cpu')
    n.data['radio_alive'].fill_(alive)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(probe,dim=1,inputs=[n.state,n.dims,out],device='cpu')
    assert int(out.numpy()[0])==expected
