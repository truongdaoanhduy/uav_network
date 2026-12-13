"""V242 targeted contracts: explicit pre-fix RED cases, same oracle on CPU and CUDA."""
from __future__ import annotations
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
import math
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import normalize_phy_inputs,WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import PKT_DATA,PKT_E2E_ACK,NEVER_US
from zhang_xue.gpu.kernels.events_v67 import _select_routable_slot_v67
from zhang_xue.gpu.kernels.random_scene_v230 import _v242_geometry_seed
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.mobility.flight_safety_energy import ZengBatteryConfig,uav_step_energy_j,trajectory_safety_violations


# An actual V67 SoA kernel; pass same state used by the full radio runtime.
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
@wp.kernel
def _probe_retx_slot(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    out[0]=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,0,0,0)

@wp.kernel
def _probe_rng(out:wp.array(dtype=wp.uint32)):
    e=wp.tid()
    # The two distinct (seed,world) pairs previously had identical 32-bit XOR root.
    sv=0 if e==0 else 1
    we=1 if e==0 else 0
    out[e]=wp.uint32(_v242_geometry_seed(we,0,sv))


def _write(net,name,value):
    a=net.data[name]
    wp.copy(a,wp.array(np.asarray(value,dtype=a.numpy().dtype),dtype=a.dtype,device=net.device))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_retransmission_owns_original_queue_slot_over_new_e2e_ack_and_hello(device):
    if device!='cpu':
        import torch
        if not torch.cuda.is_available():pytest.skip('no CUDA')
    net=WarpCompressedRadioNetworkV67(1,2,2,device=device)
    # A DATA packet is waiting for retry. An E2E ACK entered the same FIFO;
    # ordinary priority routing must not change the in-flight MAC retry frame.
    _write(net,'q_count',[[2,0,0]])
    order=net.data['q_order'].numpy();order[0,0,:2]=[0,1];_write(net,'q_order',order)
    dst=net.data['q_dst'].numpy();dst[0,0,:2]=1;_write(net,'q_dst',dst)
    typ=net.data['q_type'].numpy();typ[0,0,:2]=[PKT_DATA,PKT_E2E_ACK];_write(net,'q_type',typ)
    exp=net.data['q_expiry'].numpy();exp[0,0,:2]=10_000_000;_write(net,'q_expiry',exp)
    route=net.data['route_hop'].numpy();route[0,0,1]=1;_write(net,'route_hop',route)
    expire=net.data['route_expiry'].numpy();expire[0,0,1]=10_000_000;_write(net,'route_expiry',expire)
    _write(net,'active_slot',[[0,-1,-1]])
    _write(net,'retries',[[1,0,0]])
    out=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(_probe_retx_slot,dim=1,inputs=[net.state,net.dims,out],device=device)
    assert int(out.numpy()[0])==0,'A later E2E_ACK may not steal DATA retry ownership'


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_random_geometry_seed_pair_avoids_structural_xor_alias(device):
    if device!='cpu':
        import torch
        if not torch.cuda.is_available():pytest.skip('no CUDA')
    out=wp.zeros(2,dtype=wp.uint32,device=device)
    wp.launch(_probe_rng,dim=2,inputs=[out],device=device)
    x=out.numpy()
    assert x[0]!=x[1], 'seed=0/world1 and seed=1/world0 must not have identical RNG state'


def test_normalize_phy_accepts_tagged_aabb_but_rejects_invalid_dims():
    p=np.zeros((1,7,3),np.float32)
    b=np.array([[450.,500.,50.,-65.],[200.,200.,40.,75.]],np.float32)
    a,build,bo=normalize_phy_inputs(p,b,[],envs=1,radios=7)
    np.testing.assert_array_equal(build,b)
    assert a.shape==(1,7,3) and bo.shape==(0,2)
    with pytest.raises(ValueError):
        normalize_phy_inputs(p,[[450,500,-50,-65]],[],envs=1,radios=7)
    with pytest.raises(ValueError):
        normalize_phy_inputs(p,[[450,500,50,0]],[],envs=1,radios=7)


def test_cpu_spawn_fallback_checks_rectangle_not_circle_approximation():
    # Create only the state needed for the existing production fallback.
    # This building contains the anchor (90,110) but circular approximation
    # centred at (90,165) with radius=30 wrongly considers it outside.
    env=object.__new__(ZhangXue7NodePacketEnv)
    env.cfg=SimpleNamespace(map_size_m=1000.,dt_s=1.,uav_safe_distance_m=50.)
    env.actor_n=6
    env.cell_size_m=50.
    env.buildings=[(90.,165.,30.,-80.)]
    env.positions=np.zeros((7,3),np.float64)
    env.positions[6,:]=[0.,0.,0.]
    env._ensure_safe_spawn(1.0)
    safe=trajectory_safety_violations(env.positions[:6,:2],np.zeros((6,2)),np.ones(6,bool),
        env.buildings,map_size_m=1000.,dt_s=1.,uav_safe_distance_m=50.)
    assert not any(safe.values()),safe


def test_hover_energy_budget_analytic_180k_vs_220k():
    power=uav_step_energy_j(0.0,0.0)
    assert math.isclose(power,183.49,rel_tol=0.005)
    assert 180_000.0/power <1000
    assert 220_000.0/power >1000

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_hello_cannot_preempt_data_retx_in_actual_warp_dcf_step(device):
    if device!='cpu':
        import torch
        if not torch.cuda.is_available():pytest.skip('no CUDA')
    from zhang_xue.gpu.state_v67 import ST_BACKOFF,ST_TX
    net=WarpCompressedRadioNetworkV67(1,2,2,device=device)
    _write(net,'radio_alive',[[1,1,1]])
    _write(net,'hello_due',[[NEVER_US]*3])
    _write(net,'hello_pending',[[1,0,0]])
    _write(net,'state',[[ST_BACKOFF,0,0]])
    _write(net,'deadline',[[0,NEVER_US,NEVER_US]])
    _write(net,'q_count',[[1,0,0]])
    order=net.data['q_order'].numpy();order[0,0,0]=0;_write(net,'q_order',order)
    dst=net.data['q_dst'].numpy();dst[0,0,0]=1;_write(net,'q_dst',dst)
    typ=net.data['q_type'].numpy();typ[0,0,0]=PKT_DATA;_write(net,'q_type',typ)
    exp=net.data['q_expiry'].numpy();exp[0,0,0]=10_000_000;_write(net,'q_expiry',exp)
    pid=net.data['q_pid'].numpy();pid[0,0,0]=451;_write(net,'q_pid',pid)
    route=net.data['route_hop'].numpy();route[0,0,1]=1;_write(net,'route_hop',route)
    expire=net.data['route_expiry'].numpy();expire[0,0,1]=10_000_000;_write(net,'route_expiry',expire)
    _write(net,'active_slot',[[0,-1,-1]])
    _write(net,'retries',[[1,0,0]])
    net.step(duration_us=1,max_events=40)
    s=net.snapshot(('state','tx_pkt_id','hello_pending','active_slot','retries','overflow'))
    assert s['overflow'][0]==0
    assert s['state'][0,0]==ST_TX
    assert s['tx_pkt_id'][0,0]==451,'retry must retransmit original DATA rather than HELLO'
    assert s['hello_pending'][0,0]==1,'HELLO must remain pending, not discarded'
    assert s['active_slot'][0,0]==0
    assert s['retries'][0,0]==1

def test_known_invalid_action_must_not_advance_network_clock():
    """Keep a real RED reproducer, not a passing test with weakened assertions."""
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from pathlib import Path
    cfg=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml'
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(cfg,envs=1,device='cpu',seed=44))
    clock_before=w.network.data['now'].numpy().copy()
    actions=np.zeros((1,6,2),dtype=np.float32);actions[0,0,0]=float('nan')
    discrete=np.zeros((1,6),dtype=np.int32)
    w.step(wp.array(actions,dtype=wp.float32,device='cpu'),wp.array(discrete,dtype=wp.int32,device='cpu'))
    assert int(w.buffers['failed'].numpy()[0])==1
    assert int(w.buffers['safety_reason'].numpy()[0])&16
    np.testing.assert_array_equal(w.network.data['now'].numpy(),clock_before)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_stale_retry_route_does_not_starve_hello_control_traffic(device):
    """A vanished next-hop must not leave one radio stuck owning dead retry forever."""
    if device!='cpu':
        import torch
        if not torch.cuda.is_available():pytest.skip('no CUDA')
    net=WarpCompressedRadioNetworkV67(1,2,2,device=device)
    _write(net,'radio_alive',[[1,0,0]])
    _write(net,'hello_due',[[NEVER_US]*3])
    _write(net,'hello_pending',[[1,0,0]])
    _write(net,'q_count',[[1,0,0]])
    order=net.data['q_order'].numpy();order[0,0,0]=0;_write(net,'q_order',order)
    dst=net.data['q_dst'].numpy();dst[0,0,0]=1;_write(net,'q_dst',dst)
    typ=net.data['q_type'].numpy();typ[0,0,0]=PKT_DATA;_write(net,'q_type',typ)
    exp=net.data['q_expiry'].numpy();exp[0,0,0]=10_000_000;_write(net,'q_expiry',exp)
    _write(net,'active_slot',[[0,-1,-1]])
    _write(net,'retries',[[1,0,0]])
    # No active route for the packet; HELLO needed to rediscover one.
    net.step(duration_us=1000,max_events=128)
    s=net.snapshot(('hello_pending','q_count','retries','active_slot','event_count','overflow'))
    assert s['overflow'][0]==0
    assert s['retries'][0,0]==0,'orphaned retry must relinquish its CW/slot'
    assert s['active_slot'][0,0]==-1
    assert s['hello_pending'][0,0]==0,'control plane must be able to transmit HELLO'
    assert s['q_count'][0,0]==1,'retain unroutable application packet for store-carry-forward'
    assert s['event_count'][0]>0
