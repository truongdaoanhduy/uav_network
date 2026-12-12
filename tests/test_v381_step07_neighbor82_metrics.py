"""D6-C03 / D3-C04: Neighbor82 metric readers must not claim DSDV parity."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.metrics_v312 import (
    read_uavnetsim_gcs_metrics_v312,read_neighbor82_gcs_metrics_v381)
from zhang_xue.gpu.metrics_v313 import (
    read_production_metrics,read_neighbor82_production_metrics_v381)
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_old_dsdv_source_readers_still_reject_neighbor82():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    with pytest.raises(ValueError,match='DSDV|route'):
        read_production_metrics(w.network)
    with pytest.raises(ValueError,match='route'):
        read_uavnetsim_gcs_metrics_v312(w.network)


def test_neighbor82_metrics_read_actual_packet_counters_without_dsdv_label():
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    move=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((2,6),7,dtype=wp.int32,device='cpu')
    ph=torch.full((2,6),.1);pd=torch.full((2,6),.1)
    for _ in range(3):
        w.step_radio_power(move,dest,ph,pd)
    n=w.network
    m=read_neighbor82_gcs_metrics_v381(n)
    prod=read_neighbor82_production_metrics_v381(n)
    assert m['routing_mode']=='neighbor82'
    assert m['whole_uavnetsim_metrics_equivalence'] is False
    assert 'neighbor82' in m['source'].lower()
    assert 'NEIGHBOR82' in prod['contract']
    assert prod['source_full_uavnetsim_equivalence_proven'] is False
    assert prod['all_at_stop_gcs_offered']==int(n.data['pdr_gcs_offered'].numpy().sum())
    assert prod['all_at_stop_gcs_received']==int(n.data['pdr_gcs_received'].numpy().sum())
    assert all(r['generated_to_gcs'] >= r['delivered_to_gcs'] for r in m['rows'])


def test_neighbor82_metric_readers_reject_dsdv():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    n=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=2,grid_w=2,q_cap=8,
                                    routing_profile='dsdv',pdr_cohort_v308_optin=True)
    with pytest.raises(ValueError,match='Neighbor82'):
        read_neighbor82_gcs_metrics_v381(n)
    with pytest.raises(ValueError,match='Neighbor82'):
        read_neighbor82_production_metrics_v381(n)
