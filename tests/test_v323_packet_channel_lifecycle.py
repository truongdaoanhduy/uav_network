"""V323 original UavNetSim packet channel lifecycle: generated DATA, relayed DATA, HELLO, ACK."""
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_TTL_US,DSDV_CTRL_CAP
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue

@wp.kernel
def check_v323_channel_ownership(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    # Source Drone.generate_data_packet/channel_assigner chooses channel once.
    src_slot=_qpush_v67(s,d,e,0,PKT_DATA,500,0,2,7,PKT_TTL_US,wp.uint32(1),0,1)
    data_ch=int(s.q_expiry[e,0,src_slot + 2*d.q_cap])
    # Source relay copy.copy(packet): receiver copies channel unchanged.
    relay_slot=_qpush_v67(s,d,e,1,PKT_DATA,500,0,2,7,PKT_TTL_US,wp.uint32(3),1,1)
    s.q_expiry[e,1,relay_slot + 2*d.q_cap]=s.q_expiry[e,0,src_slot + 2*d.q_cap]
    # Pinned Dsdv.broadcast_hello_packet gets fresh channel each generation.
    _v315_ctrl_enqueue(s,d,e,0,-901,0)
    control_slot=int(s.dsdv_ctrl_head[e,0])
    hello_ch=int(s.dsdv_ctrl_ids[e,0,control_slot+DSDV_CTRL_CAP])
    # Received triggered DSDV HELLO rebuilds a new packet, so new channel draw.
    _v315_ctrl_enqueue(s,d,e,1,902,0)
    forwarded_ch=int(s.dsdv_ctrl_ids[e,1,int(s.dsdv_ctrl_head[e,1])+DSDV_CTRL_CAP])
    s.dsdv_purge_due[e,0 + 2*d.n_radio]=wp.int32(data_ch)
    s.dsdv_purge_due[e,1 + 3*d.n_radio]=s.dsdv_purge_due[e,0 + 2*d.n_radio]
    out[e,0]=data_ch
    out[e,1]=int(s.q_expiry[e,1,relay_slot + 2*d.q_cap])
    out[e,2]=hello_ch
    out[e,3]=forwarded_ch
    out[e,4]=int(s.dsdv_purge_due[e,1 + 3*d.n_radio])

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_v323_source_packet_channel_lifecycle(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(32,num_uavs=2,grid_w=2,q_cap=8,device=device,seed=44,
                          routing_profile='dsdv',source_multichannel=True)
    out=wp.zeros((32,5),device=device,dtype=wp.int32)
    wp.launch(check_v323_channel_ownership,dim=32,inputs=[net.state,net.dims,out],device=device)
    v=out.numpy()
    assert set(v.flatten().tolist()).issubset({1,6,11})
    np.testing.assert_array_equal(v[:,0],v[:,1])
    np.testing.assert_array_equal(v[:,0],v[:,4])
    assert len(set(v[:,0]))>=2
    assert len(set(v[:,2]))>=2
    assert len(set(v[:,3]))>=2
