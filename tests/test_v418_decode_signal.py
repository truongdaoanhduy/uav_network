"""Desired signal is sampled at decode; historical blackout corruption stays sticky."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_TX
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_frame_sinr_v319

@wp.kernel
def decode(s: NetworkBuffersV67, d: SimDimsV67, gain: float, exposure: float,
           kind: int, out: wp.array(dtype=wp.float32)):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.frame_tx_power[e,0]=0.1
    s.direct_ack_power_v392[e,0]=0.2
    s.gain[e,0,1]=gain
    idx=d.n_radio+(kind)*d.n_radio+1
    s.rx_rf_exposure_v383[e,idx]=exposure
    s.rx_interf_energy[e,idx]=0.001
    out[e]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,kind,100,0.00001,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("kind,gain,exposure",[
    (0,.001,.04),(0,.004,.01),(1,.001,.04),
    (0,.004,-1.),(1,.004,-1.),(0,0.,.04)])
def test_decode_signal_and_sticky_blackout(device,kind,gain,exposure):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device=device,routing_profile="dsdv")
    n.dims.ack_power_control_v392=1
    n.dims.data_power_control=1
    out=wp.zeros(1,dtype=wp.float32,device=device)
    wp.launch(decode,1,[n.state,n.dims,gain,exposure,kind,out],device=device)
    expected=0. if exposure<=0 or gain<=0 else (.2 if kind else .1)*gain/.00002
    assert out.numpy()[0]==pytest.approx(expected,rel=3e-6)
