"""Zero-delivery / TTL-expired real Warp PDR cohort, not a fabricated percentage.

We inject a genuine original source PDR offer into Warp's registry without RF
GCS delivery, then age the same packet to expiry. This is a tracker unit test,
NOT a measured network drop rate under representative RF conditions.
"""
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_TTL_US
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
from scripts.gpu.one_hop_metrics_v387 import accumulate_neighbor82_completed_v387

@wp.kernel
def _make_one_undelivered_offer_v394(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    s.now[e]=1_000_000
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,777,s.now[e]+PKT_TTL_US)


def test_expired_packet_remains_in_denominator_and_final_matured_pdr_is_zero():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,
       device='cpu',routing_profile='neighbor82',neighbor82_v377=True,
       enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    n.dims.enable_pdr_audit=1
    wp.launch(_make_one_undelivered_offer_v394,1,inputs=[n.state,n.dims],device='cpu')
    early=read_neighbor82_gcs_metrics_v381(n)['rows'][0]
    assert early['generated_to_gcs']==1 and early['delivered_to_gcs']==0
    assert early['active_unmatured_cohorts_in_ring']==1
    assert early['pdr_matured_at_cutoff'] is False
    n.data['now'].fill_(1_000_000+PKT_TTL_US+1)
    final=read_neighbor82_gcs_metrics_v381(n)['rows'][0]
    assert final['generated_to_gcs']==1 and final['delivered_to_gcs']==0
    assert final['active_unmatured_cohorts_in_ring']==0
    assert final['pdr_matured_at_cutoff'] is True
    assert final['pdr_percent_at_cutoff']==pytest.approx(0.)
    score=accumulate_neighbor82_completed_v387(n,torch.tensor([True]))
    assert score['matured_valid_completed_episodes_v393']==1
    assert score['matured_valid_pdr_percent_v393']==pytest.approx(0.)
    assert score['invalid_episodes']==0
