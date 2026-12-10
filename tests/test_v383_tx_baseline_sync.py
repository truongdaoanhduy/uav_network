import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@pytest.mark.parametrize('overlap',[False,True])
def test_step_synchronizes_rf_baseline_in_every_sinr_mode(overlap):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cpu',
        routing_profile='dsdv',overlap_weighted_sinr_optin=overlap)
    n.step(duration_us=40,max_events=10000,tx_power_w=.5)
    assert float(n.data['tx_power_current'].numpy()[0])==pytest.approx(.5)
