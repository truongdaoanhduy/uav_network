"""V408 Domain4 P1 RED/GREEN: source packet expiry, 3ch RX airtime, frozen backoff."""
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67,SimDimsV67,ST_TX,ST_DIFS,ST_IDLE,ST_BACKOFF,
    ST_WAIT_ACK,NEVER_US,PKT_DATA)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.event_finish_v383 import _finish_tx_v67
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384
from zhang_xue.gpu.kernels.event_queue_v383 import _arm_idle_v67
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93
from zhang_xue.gpu.kernels.mac_storage_v383 import _drop_source_pending_v402

@wp.kernel
def finish(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _finish_tx_v67(s,d,e,0,4.39e-13,1.0)
@wp.kernel
def overlap(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,e,500,0.1,1e-11)
from tests.test_v402_domain4_verified import arm as arm_start
@wp.kernel
def difs_finish(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _prepare_starts_v93(s,d,e,1000050,0.1,1e-11)
@wp.kernel
def drop_pending(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _drop_source_pending_v402(s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.q_dst,s.q_seq,s.q_src,s.q_type,s.q_upstream_ttl,d,e,0,0)

def network(device='cpu',routing='neighbor82',multichannel=False):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device=device,q_cap=16,
        routing_profile=routing,neighbor82_v377=(routing=='neighbor82'),
        enable_peer_telemetry=True,source_multichannel=multichannel)
    for field in ('hello_due','source_listen_poll_due','dsdv_purge_due'):
        n.data[field].fill_(NEVER_US)
    n.data['now'].fill_(1000000)
    n.data['radio_in_blackout_v396'].zero_()
    return n

def setval(n,k,idx,val):
    v=n.data[k].numpy().copy()
    v[idx]=val
    n.data[k].assign(v)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('decoded',[False,True])
def test_d4_01_midflight_expiry_retired_once_no_wait_ack(device,decoded):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device=device)
    setup=[
       ('state',(0,0),ST_TX),('next_hop',(0,0),1),('active_slot',(0,0),0),
       ('q_used',(0,0,0),1),('q_order',(0,0,0),0),
       ('q_count',(0,0),1),('q_type',(0,0,0),PKT_DATA),
       ('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
       ('q_seq',(0,0,0),7),('q_pid',(0,0,0),91),
       ('tx_pkt_id',(0,0),91),('q_expiry',(0,0,0),999999),
       ('q_upstream_ttl',(0,0,0),1),
       ('gain',(0,0,1),1e-3 if decoded else 0.)]
    for k,idx,v in setup:setval(n,k,idx,v)
    if decoded:
        # n_radio==2; frame idx=n_radio+2*tx*n_radio+rx=3.
        setval(n,'rx_rf_exposure_v383',(0,3),1.)
    wp.launch(finish,1,[n.state,n.dims],device=device)
    arr=n.data
    assert int(arr['q_count'].numpy()[0,0])==0
    assert int(arr['active_slot'].numpy()[0,0])==-1
    assert int(arr['wait_ack_deadline'].numpy()[0,0])==NEVER_US
    assert int(arr['state'].numpy()[0,0])==ST_IDLE
    assert int(arr['stats_ttl'].numpy()[0])==1
    assert int(arr['stats_retry'].numpy()[0])==0
    assert int(arr['stats_drop'].numpy()[0])==0

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('channel',[1,6,11])
def test_d4_02_multichannel_idle_receiver_counts_carrier_airtime(device,channel):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device=device,multichannel=True)
    n.dims.radio_listen_energy=1
    setval(n,'state',(0,0),ST_TX)
    setval(n,'next_hop',(0,0),1)
    setval(n,'gain',(0,0,1),1e-5)
    setval(n,'dsdv_purge_due',(0,0+2*n.dims.n_radio),channel)
    setval(n,'rx_interf_last_us',(0,0),0)
    wp.launch(overlap,1,[n.state,n.dims],device=device)
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,1])==500
    assert int(n.data['tx_union_airtime_us_v388'].numpy()[0,0])==500

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('routing',['legacy','greedy'])
def test_d4_03_legacy_greedy_resume_same_frozen_owner(device,routing):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device=device,routing=routing)
    setval(n,'hello_pending',(0,0),1)
    setval(n,'frozen',(0,0),1)
    setval(n,'backoff_rem',(0,0),180)
    setval(n,'backoff_rem',(0,n.dims.n_radio),-1)
    before=int(n.data['rng'].numpy()[0,0])
    wp.launch(arm_start,1,[n.state,n.dims],device=device)
    assert int(n.data['state'].numpy()[0,0])==ST_DIFS
    wp.launch(difs_finish,1,[n.state,n.dims],device=device)
    assert int(n.data['state'].numpy()[0,0])==ST_BACKOFF
    assert int(n.data['backoff_rem'].numpy()[0,0])==180
    assert int(n.data['rng'].numpy()[0,0])==before

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_08_difs_without_packet_does_not_consume_rng(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device=device)
    setval(n,'state',(0,0),ST_DIFS)
    setval(n,'deadline',(0,0),1000050)
    rng=int(n.data['rng'].numpy()[0,0])
    wp.launch(difs_finish,1,[n.state,n.dims],device=device)
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    assert int(n.data['deadline'].numpy()[0,0])==NEVER_US
    assert int(n.data['rng'].numpy()[0,0])==rng

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('sent',[False,True])
def test_d4_06_pending_custody_only_cleared_if_never_sent(device,sent):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=network(device=device)
    setup=[('q_src',(0,0,0),0),('q_type',(0,0,0),PKT_DATA),
        ('q_seq',(0,0,0),7),('q_dst',(0,0,0),1),
        ('q_upstream_ttl',(0,0,0),int(sent)),
        ('pending_valid',(0,0,0),1),('pending_seq',(0,0,0),7),
        ('pending_dst',(0,0,0),1),('pending_expiry',(0,0,0),1100000)]
    for k,idx,v in setup:setval(n,k,idx,v)
    wp.launch(drop_pending,1,[n.state,n.dims],device=device)
    assert int(n.data['pending_valid'].numpy()[0,0,0])==int(sent)
    if sent:
        assert int(n.data['pending_expiry'].numpy()[0,0,0])==1100000
