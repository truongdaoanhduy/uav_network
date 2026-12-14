"""Reset censoring follows live DATA, including blackout-extended lifetimes."""
import numpy as np
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import PKT_DATA,ST_TX
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381


def setval(n,key,index,value):
    a=n.data[key].numpy();a[index]=value;n.data[key].assign(a)

@pytest.mark.parametrize('live',[False,True,'inflight'])
def test_neighbor82_cohort_censoring_uses_live_queue_not_original_expiry(live):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,device='cpu',routing_profile='neighbor82',
        neighbor82_v377=True,enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    n.dims.enable_pdr_audit=1
    n.reset()
    for key,index,value in [('pdr_gcs_offered',0,1),('pdr_offer_idx',(0,0),1),
         ('pdr_seq_v308',(0,0,0),1),('pdr_expiry_v308',(0,0,0),10000000),
         ('now',0,11000000 if live else 1000000)]:setval(n,key,index,value)
    if live:
        for key,index,value in [('q_count',(0,0),1),('q_used',(0,0,0),1),
            ('q_type',(0,0,0),PKT_DATA),('q_src',(0,0,0),0),('q_dst',(0,0,0),6),
            ('q_seq',(0,0,0),1),('q_expiry',(0,0,0),20000000)]:setval(n,key,index,value)
    if live=='inflight':
        for key,index,value in [('q_expiry',(0,0,0),10000000),('state',(0,0),ST_TX),
            ('active_slot',(0,0),0),('deadline',(0,0),11001000)]:setval(n,key,index,value)
    metrics=read_neighbor82_gcs_metrics_v381(n)
    # All fixtures are immature: either original TTL is still running,
    # or a live packet has a blackout-extended expiry.
    assert metrics['rows'][0]['active_unmatured_cohorts_in_ring']==1
    n.reset()
    assert int(n.data['v313_censored_unreceived_at_reset'].numpy()[0])==int(bool(live))


def test_relay_queue_counts_live_origin_once_across_multiple_copies():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,device='cpu',routing_profile='neighbor82',
        neighbor82_v377=True,enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    n.dims.enable_pdr_audit=1
    n.reset()
    for key,index,value in [('pdr_gcs_offered',0,1),('pdr_offer_idx',(0,0),1),
        ('pdr_seq_v308',(0,0,0),77),('pdr_expiry_v308',(0,0,0),10),('now',0,20)]:
        setval(n,key,index,value)
    for radio in [1,2]:
        for key,index,value in [('q_used',(0,radio,0),1),('q_type',(0,radio,0),PKT_DATA),
            ('q_src',(0,radio,0),0),('q_dst',(0,radio,0),6),('q_seq',(0,radio,0),77),
            ('q_expiry',(0,radio,0),100)]:setval(n,key,index,value)
    metrics=read_neighbor82_gcs_metrics_v381(n)
    assert metrics['rows'][0]['active_unmatured_cohorts_in_ring']==1
    n.reset()
    assert int(n.data['v313_censored_unreceived_at_reset'].numpy()[0])==1
