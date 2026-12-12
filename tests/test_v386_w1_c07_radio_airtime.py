"""W1-C07/W3-C18: classify actual HELLO vs DATA airtime even if control switch is off."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


def test_fixed_power_dsdv_hello_is_not_misclassified_as_ack():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',routing_profile='dsdv',source_multichannel=True)
    assert n.dims.hello_power_control==0
    n.set_channel_gain(np.full((1,3,3),1.e-8,np.float32))
    n.step(duration_us=1_000_000,max_events=4096,check_host_guards=True)
    tot=int(n.data['tx_airtime'].numpy().sum())
    hu=int(n.data['hello_tx_airtime_us'].numpy().sum())
    du=int(n.data['data_tx_airtime_us'].numpy().sum())
    assert tot>0, 'Expected DSDV HELLO frames'
    assert hu>0, 'HELLO airtime was lost because HELLO power learning disabled'
    assert tot>=hu+du
    assert int(n.data['overflow'].numpy()[0])==0
