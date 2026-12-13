"""D3-C03: actual transmitted per-frame RF power must drive PHY SINR even without HELLO learning."""
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _v337_main_tx_w

@wp.kernel
def _frame_power_probe(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32)):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.frame_tx_power[e,0]=0.025
    out[e]=_v337_main_tx_w(s.frame_tx_power,s.state,d,e,0,0.1)

@pytest.mark.parametrize('hello_control,data_control,route_mode',[
    (0,1,2),  # DATA-only learned power
    (1,0,2),  # HELLO-only learned power
    (1,1,2),  # both learned
    (0,0,2),  # source DSDV explicit PHY ACK even without learned power
])
def test_active_frame_power_used_for_source_phy(hello_control,data_control,route_mode):
    net=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=1,grid_w=2,
                                       routing_profile='dsdv',device='cpu')
    net.dims.hello_power_control=hello_control
    net.dims.data_power_control=data_control
    assert net.dims.route_mode==route_mode
    out=wp.zeros((1,),dtype=wp.float32,device='cpu')
    wp.launch(_frame_power_probe,dim=1,inputs=[net.state,net.dims,out],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.025,abs=1e-6)


def test_old_legacy_without_power_controls_keeps_default_phy():
    net=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=1,grid_w=2,
                                       routing_profile='legacy',device='cpu')
    net.dims.hello_power_control=0
    net.dims.data_power_control=0
    out=wp.zeros((1,),dtype=wp.float32,device='cpu')
    wp.launch(_frame_power_probe,dim=1,inputs=[net.state,net.dims,out],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.1,abs=1e-6)
