"""V379 guarantees Neighbor82's own protocol identity and no DSDV purge work.

No real UavNetSim simulator or CUDA GPU is needed. Legacy DSDV110 stays intact
as a source-parity experiment, retrievable from the preserved V377 commit.
"""
from dataclasses import replace
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, hop_observation95_v365
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, ROUTE_TTL_US


def test_v379_active_world_is_named_neighbor82_and_has_no_dsdv_purge_timer():
    w = make_one_hop_world_v365(envs=2, seed=44, hello_frame_bytes=82,
                                neighbor82_v377=True)
    assert w.params.routing_profile == w.network.routing_profile == 'neighbor82'
    assert int(w.network.dims.route_mode) == 2  # MAC/ACK compatibility, NOT DSDV DV
    assert int(w.network.dims.neighbor82_v377) == 1
    n = w.network.data
    due = n['dsdv_purge_due'].numpy()
    assert np.all(due[:, :7] == NEVER_US)
    assert np.all(n['dsdv_trigger_generated'].numpy() == 0)
    assert np.all(n['dsdv_trigger_rebroadcast'].numpy() == 0)
    assert np.all(n['dsdv_trigger_rx'].numpy() == 0)
    # Neighbor82 does not run the DSDV waiting-list worker either.
    # Packet admission/retry is driven by its MAC heap, not a DV poll.
    assert np.all(due[:, 7:14] == NEVER_US)


def test_v379_legacy_dsdv110_baseline_is_unmodified():
    w = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=110,
                                neighbor82_v377=False)
    assert w.params.routing_profile == w.network.routing_profile == 'dsdv'
    assert int(w.network.dims.route_mode) == 2
    assert int(w.network.dims.neighbor82_v377) == 0
    assert np.all(w.network.data['dsdv_purge_due'].numpy()[:, :7] < NEVER_US)


def test_neighbor82_cannot_be_selected_without_correct_packet_mode():
    with pytest.raises(ValueError, match='requires Neighbor82 packet mode'):
        WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=3, grid_w=2,
            device='cpu', routing_profile='neighbor82', neighbor82_v377=False)
    with pytest.raises(ValueError, match='requires neighbor82_v377'):
        replace(make_world_params(envs=1, steps=4, seed=44),
                routing_profile='neighbor82').validate()


def test_actor_peer_age_is_hello_tx_age_not_ds_aoi():
    w = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82,
                                neighbor82_v377=True)
    assert w.params.ds_aoi_eta == 0.0
    assert w.params.static_raw_count is True
    t = int(w.network.data['now'].numpy()[0]); assert t > 400_000
    n=w.network.data
    times=n['hello_rx_at_us'].numpy().copy()
    times[0, 0, 1] = t - 400_000
    wp.copy(n['hello_rx_at_us'], wp.from_torch(torch.from_numpy(times.copy())))
    prev=torch.full((1,6),.1,dtype=torch.float32)
    first=hop_observation95_v365(w,prev,prev)
    assert first.shape == (1,6,95)
    assert float(first[0,0,47+5]) == pytest.approx(400_000/ROUTE_TTL_US,abs=1e-6)
    times[0, 0, 1] = t - 100_000
    wp.copy(n['hello_rx_at_us'], wp.from_torch(torch.from_numpy(times.copy())))
    second=hop_observation95_v365(w,prev,prev)
    assert float(second[0,0,47+5]) == pytest.approx(100_000/ROUTE_TTL_US,abs=1e-6)
    assert not torch.equal(first,second)


def test_explicit_neighbor82_profile_cannot_invent_two_hop_dsdv_route():
    n = WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=3, grid_w=2,
       device='cpu', routing_profile='neighbor82', neighbor82_v377=True,
       enable_peer_telemetry=True, upstream_hello_jitter=True,
       decouple_wait_ack=True, overlap_weighted_sinr_optin=True)
    gain = np.zeros((1,4,4),dtype=np.float32)
    for a,b in ((0,1),(1,2),(2,3)):
        gain[0,a,b] = gain[0,b,a] = 1.e-8
    n.set_channel_gain(gain)
    n.step(duration_us=1_200_000, max_events=16384)
    hops=n.data['route_hop'].numpy()[0]
    distances=n.data['route_dist'].numpy()[0]
    for a in range(4):
        for b in range(4):
            reachable=(a==b or abs(a-b)==1)
            assert (int(hops[a,b])==b)==reachable
            assert distances[a,b] == (0 if a==b else 1 if reachable else 127)
    assert int(n.data['dsdv_trigger_generated'].numpy()[0]) == 0
    assert int(n.data['dsdv_trigger_rebroadcast'].numpy()[0]) == 0
    assert int(n.data['overflow'].numpy()[0]) == 0
