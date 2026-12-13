import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _handle_hello_v67

@wp.kernel
def receive(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid();_handle_hello_v67(s,d,e,0,1)

@pytest.mark.parametrize('stored,fresh,accepted',[(20,20,False),(20,19,False),(20,21,True),(65535,0,True)])
def test_rejected_neighbor_sequence_cannot_overwrite_decoded_telemetry(stored,fresh,accepted):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    n.data['now'].fill_(100)
    n.data['route_seq'].numpy()[0,0,1]=stored
    n.data['route_expiry'].numpy()[0,0,1]=1000
    n.data['hello_dv_seq'].numpy()[0,1,1]=fresh
    n.data['hello_rx_at_us'].numpy()[0,0,1]=50
    n.data['hello_active_at_us'].numpy()[0,1]=80
    n.data['hello_rx_pose'].numpy()[0,0,1,:]=.1
    n.data['hello_active_pose'].numpy()[0,1,:]=.9
    wp.launch(receive,dim=1,inputs=[n.state,n.dims],device='cpu')
    # RX cache records successful receive time, not the old active TX timestamp.
    assert int(n.data['hello_rx_at_us'].numpy()[0,0,1])==(100 if accepted else 50)
    assert float(n.data['hello_rx_pose'].numpy()[0,0,1,0])==pytest.approx(.9 if accepted else .1)
