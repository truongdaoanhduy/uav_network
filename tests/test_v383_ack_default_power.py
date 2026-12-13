"""Use real TX start and event execution, without assigning frame_tx_power."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _start_v67, _v337_main_tx_w
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from tests.test_v337_tx_packet_power_audit import _network_for_data

@wp.kernel
def start_mac_ack(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    _start_v67(s,d,e,0,120,1,1,1,0.5,1.0,4.389577e-13,4.0,wp.uint32(0))
    out[e,0]=s.frame_tx_power[e,0]
    out[e,1]=_v337_main_tx_w(s.frame_tx_power,s.state,d,e,0,0.5)

@pytest.mark.parametrize('explicit',[None,.1,.5])
def test_mac_ack_inherits_current_power_unless_explicitly_configured(explicit):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,routing_profile='dsdv',device='cpu')
    if explicit is not None:
        n.dims.ack_tx_power_w=explicit
    out=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    wp.launch(start_mac_ack,dim=1,inputs=[n.state,n.dims,out],device='cpu')
    np.testing.assert_allclose(out.numpy(),.5 if explicit is None else explicit,rtol=1e-6)

def test_direct_phy_ack_default_inherits_tx_power_in_real_mac():
    n=_network_for_data()
    n.dims.hello_power_control=0
    n.set_channel_gain(np.array([[[0.,1e-11],[1e-11,0.]]],np.float32))
    for _ in range(150):
        n.step(duration_us=40,max_events=10000,tx_power_w=.5)
    assert int(n.data['stats_gcs'].numpy()[0]) == 1
    assert int(n.data['source_direct_ack_phy_ok'].numpy()[0]) >= 1
    assert int(n.data['source_direct_ack_phy_fail'].numpy()[0]) == 0
    assert int(n.data['stats_retry'].numpy()[0]) == 0
