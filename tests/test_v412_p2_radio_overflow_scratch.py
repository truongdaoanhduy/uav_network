"""D2-03: an overflow after first radio cannot leak partial debit scratch."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383

def test_legacy_radio_busy_overflow_clears_prior_lane_scratch():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,
                                  routing_profile="dsdv",device="cpu")
    n.dims.route_mode=1
    n.dims.radio_listen_energy=1
    n.data['radio_alive'].fill_(1)
    arr=np.array([[400_000,1_500_000,0]],dtype=np.int32)
    n.data['tx_airtime'].assign(arr)
    n.data['hello_tx_airtime_us'].assign(arr)
    n.data['data_tx_airtime_us'].zero_()
    n.data['rx_decoded_airtime_us'].fill_(100_000)
    battery=wp.full((1,3),100.0,dtype=wp.float32,device="cpu")
    comp=wp.zeros_like(battery)
    actual=wp.zeros_like(battery)
    blocked=wp.zeros((1,),dtype=wp.uint8,device="cpu")
    wp.launch(debit_actual_radio_v383,dim=(1,3),inputs=[
        n.state,n.dims,battery,comp,blocked,actual,1.,1.,.2,.4],device="cpu")
    assert int(n.data['overflow'].numpy()[0])==1
    assert np.all(actual.numpy()==0), actual.numpy()
    assert np.all(n.data['radio_listen_energy_j'].numpy()==0)
    assert np.all(battery.numpy()==100.0)
