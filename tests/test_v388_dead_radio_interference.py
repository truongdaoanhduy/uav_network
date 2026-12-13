"""A dead radio's stale main/sidecar state must stop contributing future RF."""
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319,_source_frame_sinr_v319

@wp.kernel
def die_mid_frame(s:NetworkBuffersV67,d:SimDimsV67,ack:int,dead_initially:int,out:wp.array(dtype=wp.float32)):
    s.state[0,0]=wp.int8(ST_TX);s.next_hop[0,0]=wp.int8(2);s.frame_tx_power[0,0]=.1
    s.gain[0,0,2]=.001;s.gain[0,1,2]=.001;s.frame_tx_power[0,1]=.1
    if ack!=0:
        s.direct_ack_end[0,1]=100;s.direct_ack_dst[0,1]=wp.int8(2)
    else:
        s.state[0,1]=wp.int8(ST_TX);s.next_hop[0,1]=wp.int8(2)
    if dead_initially!=0:s.radio_alive[0,1]=wp.uint8(0)
    _source_overlap_energy_v319(s,d,0,50,.1)
    s.radio_alive[0,1]=wp.uint8(0)
    _source_overlap_energy_v319(s,d,0,100,.1)
    out[0]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,0,0,2,0,100,.00001)
    out[1]=s.rx_interf_energy[0,d.n_radio+2]

@pytest.mark.parametrize('ack',[False,True])
@pytest.mark.parametrize('dead_initially',[False,True])
def test_dead_interferer_contributes_only_the_prefix_it_was_alive(ack,dead_initially):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    out=wp.zeros(2,dtype=wp.float32,device='cpu')
    wp.launch(die_mid_frame,1,inputs=[n.state,n.dims,int(ack),int(dead_initially),out],device='cpu')
    ratio=0.0 if dead_initially else .5
    assert out.numpy()[0]==pytest.approx(.0001/(.00001+.0001*ratio),rel=2e-6)
    assert out.numpy()[1]==pytest.approx(.0001*100*ratio,abs=2e-8)
