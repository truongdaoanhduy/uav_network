"""Independent V420 reproductions of adjudicated network findings."""
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67,SimDimsV67,NEVER_US,ST_TX,ST_IDLE,ST_DIFS,PKT_DATA)
from zhang_xue.gpu.kernels.mac_storage_v383 import _source_attempts_used_v395
from tests.test_v415_busy_cca_poll_coalescing import _put


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_dsdv_rechecks_coalesced_poll_when_tick_changes_gain(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device=device,
        q_cap=16,routing_profile='dsdv',neighbor82_v377=False,enable_peer_telemetry=True)
    start=1_599_983
    n.data['now'].fill_(start);n.data['hello_due'].fill_(NEVER_US)
    n.data['source_listen_poll_due'].fill_(NEVER_US)
    for k,i,v in [('hello_pending',(0,0),1),('backoff_rem',(0,2),-1),
        ('state',(0,1),ST_TX),('deadline',(0,1),1_600_200),
        ('gain',(0,1,0),1.e-3),('source_listen_poll_due',(0,2),start)]:_put(n,k,i,v)
    n.step(duration_us=17,max_events=4096,check_host_guards=False)
    assert int(n.data['source_listen_poll_due'].numpy()[0,2])==1_600_203
    _put(n,'gain',(0,1,0),0.)
    n.step(duration_us=10,max_events=4096,check_host_guards=False)
    assert n.data['overflow'].numpy()[0]==0
    assert n.data['state'].numpy()[0,0]==ST_DIFS
    assert n.data['deadline'].numpy()[0,0]==1_600_003+n.dims.difs_us


@wp.kernel
def read_attempt(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    out[0]=_source_attempts_used_v395(s.overflow,s.q_seq,s.q_src,s.q_type,
        s.q_upstream_ttl,s.source_attempt_count,s.source_attempt_expiry,
        s.source_attempt_key,d,0,0,0,s.now[0])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_gcs_origin_has_persistent_retry_registry(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,device=device,
        q_cap=16,routing_profile='dsdv')
    for k in ['source_attempt_key','source_attempt_expiry','source_attempt_count']:
        assert n.data[k].shape[2]==7
    now=int(n.data['now'].numpy()[0])
    for k,i,v in [('q_src',(0,0,0),6),('q_seq',(0,0,0),9),('q_type',(0,0,0),PKT_DATA),
        ('source_attempt_key',(0,0,6,9),9),('source_attempt_count',(0,0,6,9),3),
        ('source_attempt_expiry',(0,0,6,9),now+100000)]:_put(n,k,i,v)
    out=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(read_attempt,1,[n.state,n.dims,out],device=device)
    assert out.numpy()[0]==3


def test_fresh_ack_does_not_coalesce_with_inflight_ack():
    from tests.v420_network_helpers import duplicate_active_ack
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=3,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True,
        coalesce_queued_app_ack_v388=True)
    wp.launch(duplicate_active_ack,1,[n.state,n.dims],device='cpu')
    assert n.data['q_count'].numpy()[0,0]==2
    live=n.data['q_pid'].numpy()[0,0][n.data['q_used'].numpy()[0,0]!=0]
    assert set(live)=={101,102}


def test_ack_priority_eviction_preserves_contending_nonhead_data():
    from tests.v420_network_helpers import overflow_while_tail_contends
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=3,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    wp.launch(overflow_while_tail_contends,1,[n.state,n.dims],device='cpu')
    live=n.data['q_pid'].numpy()[0,0][n.data['q_used'].numpy()[0,0]!=0]
    assert set(live)=={100,102,103}
    assert n.data['backoff_rem'].numpy()[0,n.dims.n_radio]==102


@pytest.mark.parametrize('channel',[1,6,11])
def test_cpu_reference_decodes_nondefault_incoming_channel(channel):
    from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
    from zhang_xue.communication.common import Packet,PKT_DATA as CPU_DATA
    n=SevenRadioCsmaCaNetwork(num_uavs=1,grid_w=2,buildings=[],blackout_centers=[])
    n.source_multichannel=True
    n.chan_gain[:]=1e-5;np.fill_diagonal(n.chan_gain,0.)
    p=Packet(1,0,CPU_DATA,0,1,1,0,1000000);p.channel_id=channel
    n.radios[0].active_pkt=p;n.radios[0].active_next_hop=1
    n._start_tx(0,False)
    assert n.radios[1].rx_locked_tx==0
    assert n.radios[1].rx_sig_w>0


def test_cpu_cca_uses_candidate_packet_channel():
    from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
    from zhang_xue.communication.common import Packet,PKT_DATA as CPU_DATA,ST_TX_DATA
    n=SevenRadioCsmaCaNetwork(num_uavs=1,grid_w=2,buildings=[],blackout_centers=[])
    n.source_multichannel=True;n.chan_gain[:]=1e-3
    n.radios[1].mac_state=ST_TX_DATA;n.radios[1].tx_channel_id=6
    p=Packet(1,0,CPU_DATA,0,1,1,0,1000000);p.channel_id=6
    n.radios[0].active_pkt=p
    assert n._is_channel_busy_at(0)
    p.channel_id=11
    assert not n._is_channel_busy_at(0)


def test_numpy_fallback_counts_expired_cohort_with_live_custody():
    from types import SimpleNamespace
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,device='cpu',routing_profile='neighbor82',
        neighbor82_v377=True,enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    n.dims.enable_pdr_audit=1
    for k,i,v in [('pdr_gcs_offered',0,1),('pdr_seq_v308',(0,0,0),77),
        ('pdr_expiry_v308',(0,0,0),10),('now',0,20),('q_used',(0,1,0),1),
        ('q_type',(0,1,0),PKT_DATA),('q_src',(0,1,0),0),('q_dst',(0,1,0),6),
        ('q_seq',(0,1,0),77),('q_expiry',(0,1,0),100)]:_put(n,k,i,v)
    class A:
        def __init__(self,a):self.a=a
        def numpy(self):return self.a.copy()
    fallback=SimpleNamespace(data={k:A(v.numpy()) for k,v in n.data.items()},dims=n.dims,
        routing_profile=n.routing_profile)
    a=read_neighbor82_gcs_metrics_v381(n)['rows'][0]
    b=read_neighbor82_gcs_metrics_v381(fallback)['rows'][0]
    assert a['active_unmatured_cohorts_in_ring']==1
    assert b==a


@pytest.mark.parametrize('x,expected',[(100.,True),(100.01,False),(99.99,True)])
def test_cpu_blackout_matches_closed_map_boundary(x,expected):
    from zhang_xue.communication.common import is_in_blackout
    assert is_in_blackout((x,75.,50.),[(1,1)],manhattan_r=0,grid_w=2,cell_size_m=50.)==expected


def test_moving_phy_adapter_uses_supplied_grid_and_cell_size():
    from dataclasses import replace
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.mission_v80_dynamic_phy_v411 import refresh_committed_phy_v414
    w=make_one_hop_world_v365(envs=1,device='cpu',hello_frame_bytes=82,neighbor82_v377=True,
        source_dynamic_phy_v411=True,dynamic_phy_slices_v411=10)
    # Isolate the PHY adapter: the production mission remains the fixed 20x20 map.
    w.network.grid_w=2;w.cell_size_m=25.;w.blackout_r=0
    w.params=replace(w.params,blackout_shape_id=0)
    bo=w.blackout_wp.numpy().copy();bo[:]=[1,1,0];w.blackout_wp.assign(bo)
    pos=w.buffers['positions'].numpy().copy();pos[0,0,:2]=[40.,40.]
    w.buffers['positions'].assign(pos)
    refresh_committed_phy_v414(w)
    assert w.network.data['radio_in_blackout_v396'].numpy()[0,0]==1


@pytest.mark.parametrize('decoupled',[False,True])
def test_blackout_ack_abort_releases_both_supported_wait_modes(decoupled):
    from zhang_xue.gpu.state_v67 import ST_WAIT_ACK
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True,
        decouple_wait_ack=decoupled)
    n.data['hello_due'].fill_(NEVER_US)
    now=int(n.data['now'].numpy()[0])
    for k,i,v in [('q_count',(0,0),1),('q_used',(0,0,0),1),('q_order',(0,0,0),0),
        ('q_type',(0,0,0),PKT_DATA),('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
        ('q_seq',(0,0,0),42),('q_expiry',(0,0,0),now+1000000),
        ('active_slot',(0,0),0),('next_hop',(0,0),1),
        ('retries',(0,0),n.dims.max_retx-1),('radio_in_blackout_v396',(0,0),1)]:_put(n,k,i,v)
    if decoupled:
        for k,i,v in [('state',(0,0),ST_IDLE),('wait_ack_deadline',(0,0),now+50),
            ('wait_ack_nh',(0,0),1),('wait_ack_pid',(0,0),42)]:_put(n,k,i,v)
    else:
        _put(n,'state',(0,0),ST_WAIT_ACK);_put(n,'deadline',(0,0),now+50)
    n.step(duration_us=20)
    assert n.data['active_slot'].numpy()[0,0]==-1
    assert n.data['state'].numpy()[0,0]==ST_IDLE
    assert n.data['deadline'].numpy()[0,0]==NEVER_US
    assert n.data['wait_ack_deadline'].numpy()[0,0]==NEVER_US
    assert n.data['stats_drop'].numpy()[0]>=1
