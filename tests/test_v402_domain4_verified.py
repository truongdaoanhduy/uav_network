"""V402 Domain4: actual Warp DCF / TTL / snapshot / network regression checks."""
from zhang_xue.gpu.network_view_v418_arm_idle_v67 import NV418_arm_idle_v67_0,NV418_arm_idle_v67_1,NV418_arm_idle_v67_2
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
from zhang_xue.gpu.network_view_v411_handle_ack_timeout_v395 import NV411_handle_ack_timeout_v395_0,NV411_handle_ack_timeout_v395_1,NV411_handle_ack_timeout_v395_2
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
import pytest,numpy as np,torch,warp as wp
from tests.test_v399_blackout_expiry import network,setval
from zhang_xue.gpu.state_v67 import (NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_E2E_ACK,
  ST_WAIT_ACK,ST_IDLE,ST_TX,ST_DIFS,NEVER_US,SOURCE_PHY_ACK_CAP)
from zhang_xue.gpu.kernels.event_queue_v383 import _select_routable_slot_v67,_arm_idle_v67
from zhang_xue.gpu.kernels.event_phases_v395 import _handle_ack_timeout_v395
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67
from zhang_xue.gpu.kernels.dest_v341 import resolve_recipient8_v341
from zhang_xue.gpu.kernels.event_finish_v383 import _neighbor82_frame_expired_v402

@wp.kernel
def prune(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid();_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,int(s.now[e]))
@wp.kernel
def timeout(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid();_handle_ack_timeout_v395(NV411_handle_ack_timeout_v395_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,frozen=s.frozen,next_hop=s.next_hop,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_order=s.q_order),NV411_handle_ack_timeout_v395_1(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop),NV411_handle_ack_timeout_v395_2(stats_retry=s.stats_retry,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),d,e,0,int(s.now[e]),0)
@wp.kernel
def busy(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid();out[e]=_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,0,0.1,1e-12)
@wp.kernel
def arm(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid();_arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline),d,e,0,int(s.now[e]),0.1,1e-12)
@wp.kernel
def expired(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid();out[e]=_neighbor82_frame_expired_v402(s.now,s.q_expiry,d,e,0,0)

def seed(n,expiry=1100000,ptype=PKT_DATA):
    for k,i,v in [('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_order',(0,0,0),0),('q_type',(0,0,0),ptype),('q_expiry',(0,0,0),expiry),
        ('q_src',(0,0,0),0),('q_dst',(0,0,0),1),('q_seq',(0,0,0),77),
        ('pending_valid',(0,0,0),1),('pending_seq',(0,0,0),77),
        ('pending_dst',(0,0,0),1),('pending_entries',(0,0,0),2),
        ('pending_expiry',(0,0,0),expiry)]:
        setval(n,k,i,v)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_01_hard_retry_drop_releases_exact_source_snapshot(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA missing')
    n=network(device);seed(n);n.dims.max_retx=3
    setval(n,'active_slot',(0,0),0);setval(n,'retries',(0,0),2)
    wp.launch(timeout,1,[n.state,n.dims],device=device)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['q_count'].numpy()[0,0])==0
    for k in ('pending_valid','pending_seq','pending_expiry','pending_entries'):
        assert int(n.data[k].numpy()[0,0,0])==0,k
    assert int(n.data['pending_dst'].numpy()[0,0,0])==-1

@pytest.mark.parametrize('ptype',[PKT_DATA,PKT_E2E_ACK])
def test_d4_01_ttl_prune_only_releases_source_data_pending(ptype):
    n=network();seed(n,expiry=999999,ptype=ptype)
    wp.launch(prune,1,[n.state,n.dims],device='cpu')
    assert int(n.data['q_count'].numpy()[0,0])==0
    assert int(n.data['pending_valid'].numpy()[0,0,0])==(0 if ptype==PKT_DATA else 1)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_05_xue_blackout_preserves_queued_application_ack_ttl(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA missing')
    n=network(device)
    for k,i,v in [('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_type',(0,0,0),PKT_E2E_ACK),('q_expiry',(0,0,0),1000100),
        ('q_src',(0,0,0),1),('q_seq',(0,0,0),55)]:setval(n,k,i,v)
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['q_expiry'].numpy()[0,0,0])==1010100

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_09_own_ack_sidecar_is_excluded_from_source_cca(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA missing')
    n=network(device);n.data['radio_in_blackout_v396'].zero_()
    setval(n,'direct_ack_end',(0,0),1002000)
    out=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(busy,1,[n.state,n.dims,out],device=device)
    assert int(out.numpy()[0])==0  # owner selected upstream self-ACK exclusion

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_11_e2e_ack_has_bounded_actual_attempts_across_route_flaps(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA missing')
    n=network(device);n.dims.max_retx=5
    for k,i,v in [('q_used',(0,0,0),1),('q_count',(0,0),1),
       ('q_order',(0,0,0),0),('q_type',(0,0,0),PKT_E2E_ACK),
       ('q_expiry',(0,0,0),1100000),('q_upstream_ttl',(0,0,0),5),
       ('retries',(0,0),0)]:setval(n,k,i,v)
    wp.launch(prune,1,[n.state,n.dims],device=device)
    assert int(n.data['q_count'].numpy()[0,0])==0
    assert int(n.data['stats_drop'].numpy()[0])==1

@pytest.mark.parametrize('now,yes',[(1099999,0),(1100000,1),(1100001,1)])
def test_d4_10_app_rx_ttl_strict_boundary(now,yes):
    n=network();setval(n,'q_expiry',(0,0,0),1100000);setval(n,'now',(0,),now)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(expired,1,[n.state,n.dims,out],device='cpu')
    assert int(out.numpy()[0])==yes

def test_d4_12_difs_does_not_draw_rng_before_packet_owner_is_selected():
    n=network();setval(n,'radio_in_blackout_v396',(0,0),0)
    setval(n,'hello_pending',(0,0),1)
    before=int(n.data['rng'].numpy()[0,0])
    wp.launch(arm,1,[n.state,n.dims],device='cpu')
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    from tests.test_v415_source_cca_poll import poll_and_arm
    feed=int(n.data['now'].numpy()[0])+10
    n.data['now'].fill_(feed)
    wp.launch(poll_and_arm,1,[n.state,n.dims,feed],device='cpu')
    assert int(n.data['state'].numpy()[0,0])==ST_DIFS
    assert int(n.data['rng'].numpy()[0,0])==before
    assert int(n.data['frozen'].numpy()[0,0])==0

def test_d4_15_invalid_world_wipes_previous_destination():
    n=network()
    dest=wp.full((1,n.dims.n_uav),7,dtype=wp.int32,device='cpu')
    act=wp.full((1,n.dims.n_uav),1,dtype=wp.int32,device='cpu')
    mask=wp.zeros((1,n.dims.n_uav,3),dtype=wp.uint8,device='cpu')
    failed=wp.full((1,),1,dtype=wp.uint8,device='cpu')
    wp.launch(resolve_recipient8_v341,(1,n.dims.n_uav),
       [n.state,n.dims,act,dest,failed,mask],device='cpu')
    assert np.all(dest.numpy()==-1)

def test_d4_16_no_listen_timer_spinning_under_blackout():
    n=network()
    setval(n,'source_listen_poll_due',(0,0),1000001)
    setval(n,'source_listen_poll_due',(0,n.dims.n_radio),1000001)
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['source_listen_poll_due'].numpy()[0,0])==NEVER_US
    assert int(n.data['source_listen_poll_due'].numpy()[0,n.dims.n_radio])==NEVER_US

def test_d4_02_static_dc_reserved_once_not_8x_per_ack_sidecar():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    base=max(float(w.pa_static_w)+float(w.pa_slope)*.1,float(w.params.radio_rx_power_w_v345))
    rf=base+SOURCE_PHY_ACK_CAP*float(w.pa_slope)*.1
    expected=steady_full_step_reserve_j(w.params.v_max_mps,w.params.dt_s,.1,radio_power_w=rf)*(1+1e-5)
    assert w.full_step_reserve_j==pytest.approx(expected,rel=1e-6)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_18_invalid_rf_world_preserves_all_three_head_buffers(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA missing')
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=2,device=device,neighbor82_v377=True,
        hello_frame_bytes=82,learned_ack_power_v392=True)
    names=['hello_power_setting','data_power_setting','ack_power_setting_v392']
    old={name:w.network.data[name].numpy().copy() for name in names}
    act=wp.zeros((2,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((2,6),dtype=wp.int32,device=device)
    h=torch.full((2,6),.075,dtype=torch.float32,device=device);h[1,0]=float('nan')
    d=torch.full((2,6),.055,dtype=torch.float32,device=device)
    a=torch.full((2,6),.065,dtype=torch.float32,device=device)
    w.step_radio_power(act,dest,h,d,ack_power_w=a,strict=False)
    assert int(w.network.data['overflow'].numpy()[1])==1
    for name in names:
        np.testing.assert_array_equal(w.network.data[name].numpy()[1],old[name][1],err_msg=name)
