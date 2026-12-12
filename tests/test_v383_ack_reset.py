import numpy as np
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

def test_selective_reset_clears_all_ack_diagnostics_and_overlap_storage():
    n=WarpCompressedRadioNetworkV67(2,num_uavs=3,grid_w=2,device='cpu',routing_profile='dsdv')
    names=['source_direct_ack_phy_ok','source_direct_ack_phy_fail','source_direct_ack_last_sinr_db','rx_interf_energy','rx_rf_exposure_v383']
    for key in names:n.data[key].fill_(7)
    n.reset(np.array([True,False]))
    for key in names:
        assert (n.data[key].numpy()[0] == 0).all(),key
        assert (n.data[key].numpy()[1] == 7).all(),key
