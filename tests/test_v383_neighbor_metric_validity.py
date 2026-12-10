from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381

def test_zero_offer_and_invalid_cohort_have_no_numeric_pdr():
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network
    n.data['pdr_gcs_offered'].numpy()[1]=1
    n.data['pdr_invalid'].numpy()[1,0]=1
    rows=read_neighbor82_gcs_metrics_v381(n)['rows']
    assert rows[0]['generated_to_gcs']==0
    assert rows[0]['pdr_percent_at_cutoff'] is None
    assert rows[1]['cohort_invalid'] is True
    assert rows[1]['pdr_percent_at_cutoff'] is None

def test_neighbor_hello_fifo_loss_is_reported_without_a_dsdv_parity_exception():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    w.network.data['dsdv_control_lost'].fill_(1)
    result=read_neighbor82_production_metrics_v381(w.network)
    assert result['legacy_storage_control_lost']==1
    assert result['source_full_uavnetsim_equivalence_proven'] is False
