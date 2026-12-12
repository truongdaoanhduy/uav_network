import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@pytest.mark.parametrize('profile,flag',[('dsdv',True),('neighbor82',False)])
def test_profile_and_neighbor_packet_mode_cannot_disagree(profile,flag):
    with pytest.raises(ValueError,match='Neighbor82|neighbor82'):
        WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,device='cpu',
            routing_profile=profile,neighbor82_v377=flag,enable_peer_telemetry=True)
