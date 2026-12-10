"""Single-channel mode-2 has the same allocated ACK capacity as multichannel."""
import numpy as np
import pytest
import warp as wp
from tests.test_v324_source_phy_ack_capacity import _fill_direct_ack_cap
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP

@pytest.mark.parametrize('profile',['dsdv','neighbor82'])
def test_single_channel_uses_all_source_ack_slots_without_overwriting(profile):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,device='cpu',
        routing_profile=profile,neighbor82_v377=(profile=='neighbor82'),
        enable_peer_telemetry=(profile=='neighbor82'))
    out=wp.zeros((1,SOURCE_PHY_ACK_CAP+1),dtype=wp.int32,device='cpu')
    wp.launch(_fill_direct_ack_cap,dim=1,inputs=[n.state,n.dims,out],device='cpu')
    np.testing.assert_array_equal(out.numpy()[0,:SOURCE_PHY_ACK_CAP],np.arange(SOURCE_PHY_ACK_CAP))
    assert out.numpy()[0,-1] == -1
    assert n.data['overflow'].numpy()[0] == 4
    for k in range(SOURCE_PHY_ACK_CAP):
        assert n.data['direct_ack_pid'].numpy()[0,1+k*n.dims.n_radio] == 1000+k
