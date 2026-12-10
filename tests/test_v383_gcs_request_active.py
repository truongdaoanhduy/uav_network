"""V1-C12/V3-C01: exercise the resolver used by OneHopWorldV365."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import resolve_one_hop_v365, make_one_hop_world_v365
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@pytest.mark.parametrize('admissible', [False, True])
def test_active_resolver_counts_alive_dirty_requests_before_admission(admissible):
    n = WarpCompressedRadioNetworkV67(5, num_uavs=6, grid_w=2,
        routing_profile='neighbor82', neighbor82_v377=True,
        enable_peer_telemetry=True, enable_peer=True, device='cpu')
    g = n.dims.gcs_id
    n.data['now'].fill_(100)
    n.data['radio_alive'].fill_(1)
    n.data['dirty_dest'].fill_(1)
    n.data['hello_rx_at_us'].fill_(50)
    n.data['route_hop'].numpy()[:, :, g] = g
    n.data['route_dist'].numpy()[:, :, g] = 1
    n.data['route_expiry'].fill_(1000000)
    n.data['radio_alive'].numpy()[1, :6] = 0
    n.data['dirty_dest'].numpy()[2, :6, g] = 0
    codes = np.full((5, 6), 7, dtype=np.int32)
    codes[3] = 0
    blocked = wp.array(np.array([0,0,0,0,1], np.uint8), dtype=wp.uint8, device='cpu')
    mask = wp.full((5,6,3), int(admissible), dtype=wp.uint8, device='cpu')
    dest = wp.full((5,6), -99, dtype=wp.int32, device='cpu')
    wp.launch(resolve_one_hop_v365, dim=(5,6), inputs=[n.state,n.dims,
        wp.array(codes,dtype=wp.int32,device='cpu'), dest, blocked, mask],device='cpu')
    assert n.data['pdr_gcs_requested'].numpy().tolist() == [6,0,0,0,0]
    assert (dest.numpy()[0] == (g if admissible else -1)).all()
    assert (dest.numpy()[1:] == -1).all()


def test_one_hop_neighbor82_step_records_requests_without_creating_silent_offers():
    w = make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    xy = wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    power = torch.full((1,6),.1)
    w.step_radio_power(xy,wp.zeros((1,6),dtype=wp.int32,device='cpu'),power,power)
    n=w.network
    before=int(n.data['pdr_gcs_requested'].numpy()[0])
    assert before == 0
    w.step_radio_power(xy,wp.full((1,6),7,dtype=wp.int32,device='cpu'),power,power)
    assert int(n.data['pdr_gcs_requested'].numpy()[0])-before == 6
