"""V340: packet-backed peer DS dissemination, GCS evidence forwarding and dedup."""

import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.peer_ds_evidence_v340 import make_peer_world_v340, run_peer_then_mule_v340
from scripts.gpu.network_peer_observation_v339 import network_actor85_from_world_v339


def test_v340_peer_then_mule_moves_original_uav0_evidence_without_uav0_gcs_send():
    disabled=run_peer_then_mule_v340(envs=2,seed=44,peer_steps=6,gcs_steps=8,data_mule=False)
    enabled=run_peer_then_mule_v340(envs=2,seed=44,peer_steps=6,gcs_steps=8,data_mule=True)
    for r in (disabled,enabled):
        assert r['peer_data_deliveries']>=12
        assert r['other_uavs_holding_origin0_cells']>0
        assert r['app_data_sent_directly_to_gcs_by_origin0']==0
        assert r['gcs_received_packet_count']>0
        assert r['mac_overflow_count']==0
        assert r['network_peer_discovery_from_hello']
    assert disabled['gcs_origin0_evidence_cells']==0
    assert enabled['gcs_origin0_evidence_cells']>0
    assert enabled['gcs_origin0_evidence_cells']<=enabled['other_uavs_holding_origin0_cells']


def test_v340_peer_evidence_not_double_counted_and_hello_is_local():
    world=make_peer_world_v340(envs=1,seed=44,data_mule=True)
    motion=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    send_peer=wp.full((1,6),2,dtype=wp.int32,device='cpu')
    for _ in range(5):world.step_hello_power(motion,send_peer,torch.full((1,6),.1))
    net=world.network.data
    gen=net['ledger_gen'].numpy()[0]
    pos=net['ledger_pos'].numpy()[0]
    neg=net['ledger_neg'].numpy()[0]
    assert int(net['stats_peer'].numpy()[0])>0
    count=0
    for receiver in range(6):
        for origin in range(6):
            if receiver==origin:continue
            known=gen[receiver,origin,:]>=0
            count+=int(known.sum())
            # EWMA mode stores immutable origin/cell generations and replaces
            # duplicates rather than summing independent DS evidence.
            assert np.all(pos[receiver,origin,known]<=pos[origin,origin,known])
            assert np.all(neg[receiver,origin,known]<=neg[origin,origin,known])
    assert count>0
    assert network_actor85_from_world_v339(world).shape==(1,6,85)
    assert world.network.dims.decentralized_peer_select==1


def test_v340_fails_closed_if_route_selection_or_network_telemetry_is_oracle():
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from scripts.gpu.peer_ds_evidence_v340 import HelloPeerEvidenceWorldV340
    base=make_world_params(envs=1,steps=4,seed=44)
    with pytest.raises(ValueError,match='decoded HELLO'):
        HelloPeerEvidenceWorldV340(replace(base,enable_peer=True,enable_data_mule=True))
    with pytest.raises(ValueError,match='decentralized'):
        HelloPeerEvidenceWorldV340(replace(base,obs_schema_v2=True,enable_peer=True,
                                          decentralized_peer_select=False))
