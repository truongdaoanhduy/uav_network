"""V313 per-episode counters must persist across selective GPU-world reset."""
from __future__ import annotations
import numpy as np
import pytest
try:
    import warp as wp
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.metrics_v313 import read_production_metrics
except ImportError:
    wp=None

DEVICES=['cpu'] + (['cuda:0'] if wp is not None and wp.is_cuda_available() else [])


def _set(net,name,index,value):
    v=net.data[name].numpy()
    v[index]=value
    wp.copy(net.data[name],wp.array(v,dtype=net.data[name].dtype,device=net.device))


@pytest.mark.parametrize('device', DEVICES)
def test_v313_reset_preserves_complete_and_partial_separate(device):
    net=WarpCompressedRadioNetworkV67(
        num_envs=2,num_uavs=2,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',pdr_cohort_v308_optin=True,
    )
    net.dims.enable_pdr_audit=1
    assert read_production_metrics(net)['completed_episodes_count']==0
    # First world terminates after 2s with 2 offers, 1 received,
    # and 1 pending frame whose deadline extends beyond the reset.
    _set(net,'now',(0,),2000000)
    _set(net,'pdr_gcs_offered',(0,),2)
    _set(net,'pdr_gcs_received',(0,),1)
    _set(net,'stats_gcs_delivery_delay_us_v312',(0,),1000)
    _set(net,'stats_gcs_delivery_bits_v312',(0,),720)
    _set(net,'pdr_seq_v308',(0,0,0),7)
    _set(net,'pdr_expiry_v308',(0,0,0),8000000)
    _set(net,'pdr_seq_v308',(0,0,1),-6)
    _set(net,'pdr_expiry_v308',(0,0,1),8000000)
    net.reset(np.array([1,0],dtype=np.uint8))
    m=read_production_metrics(net)
    assert m['completed_episodes_count']==1
    assert m['completed_gcs_offered']==2
    assert m['completed_gcs_received']==1
    assert m['completed_episode_delivery_ratio_percent']==50.
    assert m['completed_unreceived_censored_by_reset']==1
    assert m['completed_mean_gcs_e2e_delay_ms']==1.
    assert m['active_episode_gcs_offered']==0
    assert m['scientific_pdr_counter_valid']
    # Current world 1 started one offer but did not terminate yet.
    _set(net,'pdr_gcs_offered',(1,),1)
    _set(net,'now',(1,),1000000)
    m=read_production_metrics(net)
    assert m['completed_episode_delivery_ratio_percent']==50.
    assert m['all_at_stop_gcs_offered']==3
    assert m['all_at_stop_gcs_received']==1


@pytest.mark.parametrize('device',DEVICES)
def test_v313_invalid_completed_cohort_cannot_claim_pdr(device):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=1,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',pdr_cohort_v308_optin=True,
    )
    net.dims.enable_pdr_audit=1
    _set(net,'now',(0,),1000000)
    _set(net,'pdr_invalid',(0,0),1)
    net.reset(np.array([1],dtype=np.uint8))
    m=read_production_metrics(net)
    assert m['invalid_pdr_episode_count']==1
    assert m['completed_episode_delivery_ratio_percent'] is None
    assert not m['scientific_pdr_counter_valid']


@pytest.mark.parametrize('device',DEVICES)
def test_v313_dsdv_gcs_multihop_works_with_peer_application_disabled(device):
    """Network relay is independent of optional app PEER/mule forwarding."""
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device=device,
        routing_profile='dsdv',
        enable_peer=False,enable_data_mule=False,
        cw_inclusive_upper=0,enable_strongest_capture=True,
        upstream_hello_jitter=True,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,pdr_cohort_v308_optin=True,
    )
    net.dims.enable_pdr_audit=1
    gains=np.zeros((1,3,3),np.float32)
    for i,j in ((0,1),(1,2)):
        gains[0,i,j]=gains[0,j,i]=9.88096121e-9
    net.set_channel_gain(gains)
    for _ in range(3):
        net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['route_hop'].numpy()[0,0,2])==1
    net.sense_batch(np.array([[0,-1]],np.int32),
                    np.array([[1,0]],np.int32),t_s=3)
    net.inject_compact3(np.array([[1,0]],np.int32),
                        np.array([[[0,0],[100,0]]],np.float32))
    for _ in range(4):
        net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['stats_gcs'].numpy()[0])==1
    assert int(net.data['stats_mac_ack'].numpy()[0])>=2
    assert int(net.data['pdr_gcs_offered'].numpy()[0])==1
    assert int(net.data['pdr_gcs_received'].numpy()[0])==1
    assert int(net.data['overflow'].numpy()[0])==0
    assert read_production_metrics(net)['all_at_stop_delivery_ratio_percent']==100.
