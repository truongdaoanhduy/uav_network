"""D3-C02: prevent a Neighbor82 HELLO with missing telemetry snapshot."""
import numpy as np
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


@pytest.mark.parametrize('profile', ['neighbor82', 'dsdv'])
def test_neighbor82_without_required_telemetry_fails_before_world_setup(profile):
    with pytest.raises(ValueError, match='Neighbor82.*telemetry'):
        WarpCompressedRadioNetworkV67(
            num_envs=1,num_uavs=3,grid_w=2,device='cpu',
            routing_profile=profile,neighbor82_v377=True,
            enable_peer_telemetry=False,
        )


def test_neighbor82_with_telemetry_retains_direct_neighbors_only():
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=3,grid_w=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,
        enable_peer_telemetry=True,upstream_hello_jitter=True,
    )
    gains=np.zeros((1,4,4),np.float32)
    for a,b in [(0,1),(1,2),(2,3)]:
        gains[0,a,b]=gains[0,b,a]=1.e-8
    net.set_channel_gain(gains)
    net.step(duration_us=1_200_000,max_events=16384)
    routes=net.data['route_hop'].numpy()[0]
    assert routes[0,1]==1
    assert routes[0,2]==-1
    assert routes[1,0]==0
    assert int(net.data['overflow'].numpy()[0])==0
