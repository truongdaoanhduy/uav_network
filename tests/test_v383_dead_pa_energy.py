import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.hello_power_v337 import apply_hello_extra_energy_v337
from zhang_xue.gpu.kernels.data_power_v343 import apply_data_extra_energy_v343
from zhang_xue.gpu.kernels.ack_power_v373 import apply_ack_extra_energy_v373

@pytest.mark.parametrize('kind',['hello','data','ack'])
@pytest.mark.parametrize('empty',[False,True])
def test_pa_corrections_cannot_resurrect_dead_radio_or_empty_battery(kind,empty):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cpu')
    n.data['radio_alive'].fill_(int(empty))
    bat=wp.full((1,2),0. if empty else 10.,dtype=wp.float32,device='cpu')
    comp=wp.full((1,2),.125,dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    if kind=='ack':
        n.data['tx_airtime'].fill_(100000)
        kernel=apply_ack_extra_energy_v373;args=[.025]
    else:
        n.data[kind+'_extra_energy_j'].fill_(-.1)
        kernel=apply_hello_extra_energy_v337 if kind=='hello' else apply_data_extra_energy_v343
        args=[]
    wp.launch(kernel,dim=(1,1),inputs=[n.state,bat,comp,blocked,*args],device='cpu')
    assert float(bat.numpy()[0,0])==(0. if empty else 10.)
    assert float(comp.numpy()[0,0])==0.
