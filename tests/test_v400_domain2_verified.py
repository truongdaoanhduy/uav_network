"""V400 Domain 2 - deterministic source-level RED/GREEN CPU checks."""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386


def _ledger_world(short_tx_us: int, excess_j: float=0.0, device='cpu'):
    # All buffers and simulator units mirror V399: one per-UAV step and 0.2W listen.
    e,u=1,6
    def ar():return wp.zeros((e,u),dtype=wp.float32,device=device)
    net={k:ar() for k in ('tx_airtime','hello_tx_airtime_us','data_tx_airtime_us',
        'hello_extra_energy_j','data_extra_energy_j','ack_extra_energy_j_v392',
        'radio_listen_energy_j','tx_union_airtime_us_v388')}
    buf={k:ar() for k in ('step_radio_energy_j','battery','step_retired_writeoff_j',
                         'battery_comp')}
    torch.as_tensor(wp.to_torch(net['tx_airtime']))[0,0]=short_tx_us
    torch.as_tensor(wp.to_torch(net['hello_tx_airtime_us']))[0,0]=short_tx_us
    listen=np.float32(0.2-0.2*short_tx_us*1e-6)
    tx_nom=np.float32(1.0*short_tx_us*1e-6)
    fund=np.float32(np.float32(listen+tx_nom)+np.float32(excess_j))
    wp.to_torch(net['radio_listen_energy_j'])[0,0]=float(listen)
    wp.to_torch(buf['step_radio_energy_j'])[0,0]=float(fund)
    wp.to_torch(buf['battery']).fill_(99.7)
    world=SimpleNamespace(network=SimpleNamespace(data=net,dims=SimpleNamespace(n_uav=6,
       ack_tx_power_w=0.1,ack_power_control_v392=1,route_mode=2)),
       buffers=buf,pa_dc_w=1.,pa_slope=5.,
       params=SimpleNamespace(tx_power_w=.1),_actual_radio_v383=True)
    before=torch.full((1,6),100.,dtype=torch.float32,device=device)
    return world,before

@pytest.mark.parametrize('us',[1,2,3,4,5,6,7,8,10,20])
def test_d2_01_short_tx_ulp_does_not_crash(us):
    w,b=_ledger_world(us)
    out=decompose_step_energy_v386(w,b,.1)
    assert out['unattributed_radio_j']<=3e-8
    assert out['hello_j']>=0.
    assert out['hello_j'] <= us*1e-6+1e-9


def test_d2_01_real_tx_energy_discrepancy_still_fails():
    w,b=_ledger_world(5,excess_j=1e-4)
    with pytest.raises(RuntimeError,match='TX ledger does not balance'):
        decompose_step_energy_v386(w,b,.1)


def test_d2_05_compensated_preflight_and_mute_agree():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.kernels.energy_preflight_v383 import snapshot_preflight_v400
    from zhang_xue.gpu.kernels.mission_energy_v252 import mute_unfunded_v400
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers
    reserve=w.full_step_reserve_j
    # Preserve the compensated preflight test after D4 PA reserve changed.
    rounded=float(np.nextafter(np.float32(reserve),np.float32(np.inf)))
    assert rounded>reserve
    b['battery'].fill_(rounded)
    gap=rounded-reserve
    ulp=float(np.spacing(np.float32(rounded)))
    b['battery_comp'].fill_(gap+ulp)
    b['step_blocked'].zero_()
    w.network.data['radio_alive'].fill_(1)
    wp.launch(snapshot_preflight_v400,(1,6),inputs=[b['battery'],b['battery_comp'],b['step_blocked'],reserve,
        b['preflight_retire_v383'],b['step_retired_writeoff_j']],device='cpu')
    wp.launch(mute_unfunded_v400,1,inputs=[w.network.state,b['preflight_retire_v383'],b['step_blocked']],device='cpu')
    assert np.all(b['preflight_retire_v383'].numpy()==1)
    assert np.all(w.network.data['radio_alive'].numpy()[0,:6]==0)


@pytest.mark.parametrize('accelerated',[False,True])
def test_d2_04_padding_wall_bounded_braking_and_positive_energy(accelerated):
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.zhang_wall_motion_v400 import _move_nominal_force_v400,_move_nominal_force_accel_v400
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers
    pos=b['positions'].numpy().copy();pos[0,0,:2]=[1199.9,500.]
    b['positions'].assign(pos)
    b['velocities'].zero_();wp.to_torch(b['velocities'])[0,0,0]=40.
    b['candidates'].zero_();wp.to_torch(b['candidates'])[0,0,0]=40.
    b['battery'].fill_(10000.);b['battery_comp'].zero_();b['failed'].zero_();b['step_blocked'].zero_()
    kernel=_move_nominal_force_accel_v400 if accelerated else _move_nominal_force_v400
    # V406: the original V400 test expected fictional 32->24->16->8->0
    # outward velocity at the wall. That test preserved the audited defect.
    # Wall impulse is external and post-contact normal velocity is 0 immediately;
    # nominal acceleration bound applies to commanded motion, not hard contact.
    for step in range(5):
        before=b['battery'].numpy()[0,0]
        wp.launch(kernel,1,inputs=[b['positions'],b['velocities'],b['candidates'],b['v_safe'],
            b['pos_xy'],b['pos_prev_xy'],b['battery'],b['battery_comp'],w.network.state,
            b['failed'],b['unsafe_mask'],b['intervention'],b['step_blocked'],1.,200.,0.,8.],device='cpu')
        cur=float(b['velocities'].numpy()[0,0,0])
        assert cur==pytest.approx(0.0,abs=1.e-5)
        assert float(b['positions'].numpy()[0,0,0])==1200.
        assert float(b['v_safe'].numpy()[0,0,0]) <= .11
        # Unlike the old V400 fiction, a stationary UAV cannot earn
        # a below-hover propulsion discount during repeated wall contact.
        assert float(before-b['battery'].numpy()[0,0])>=183.0


from zhang_xue.gpu.kernels.battery_debit_v388 import debit_battery_v388
@wp.kernel
def _d2_zero_debit(b:wp.array2d(dtype=wp.float32),c:wp.array2d(dtype=wp.float32)):
    debit_battery_v388(b,c,0,0,0.)


def test_d2_10_zero_debit_exhausted_kahan_balance_clears_battery():
    battery=wp.full((1,1),.125,dtype=wp.float32,device='cpu')
    comp=wp.full((1,1),.125,dtype=wp.float32,device='cpu')
    wp.launch(_d2_zero_debit,1,inputs=[battery,comp],device='cpu')
    assert battery.numpy()[0,0]==0 and comp.numpy()[0,0]==0


def test_d2_14_legacy_v79_does_not_move_on_preexisting_mac_overflow():
    from zhang_xue.gpu.mission_v79 import GPUWorldV79Params,WarpParallelMissionV79
    w=WarpParallelMissionV79(GPUWorldV79Params(envs=1,device='cpu',seed=44))
    before_xyz=w.buffers['positions'].numpy().copy()
    before_battery=w.buffers['battery'].numpy().copy()
    w.network.data['overflow'].fill_(1)
    action=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    w.step(action,dest)
    assert np.array_equal(w.buffers['positions'].numpy(),before_xyz)
    assert np.array_equal(w.buffers['battery'].numpy(),before_battery)
    assert int(w.buffers['done'].numpy()[0])==1
    assert int(w.buffers['termination_reason'].numpy()[0])==16


def test_d2_11_blackout_penalty_uses_pre_motion_battery():
    from dataclasses import replace
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    w.params=replace(w.params,w_blackout_aoi_v395=.1)
    w.buffers['battery'].zero_()
    w.buffers['battery_pre_motion_v384'].zero_()
    wp.to_torch(w.buffers['battery_pre_motion_v384'])[0,0]=10.
    w.buffers['blackout_staleness_norm'].zero_()
    wp.to_torch(w.buffers['blackout_staleness_norm'])[0,0]=1.
    w.buffers['reward'].zero_();w.buffers['failed'].zero_()
    w.buffers['step_blocked'].zero_()
    w._apply_blackout_penalty_v395(w.buffers['step_blocked'])
    assert float(w.buffers['reward'].numpy()[0])==pytest.approx(-.1/6.,abs=1e-6)  # D3 Eq.(15): fleet K-normalized


from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234,_segment_hits_rounded_rect_xy_v394
@wp.kernel
def _d2_13_corner_geometry(out:wp.array(dtype=wp.int32)):
    out[0]=_segment_hits_rect_xy_v234(11.8,11.8,11.8,11.8,0.,0.,12.001,12.001)
    out[1]=_segment_hits_rounded_rect_xy_v394(11.8,11.8,11.8,11.8,0.,0.,10.,10.,2.001)


def test_d2_13_rounded_rect_does_not_reject_corner_gap():
    import inspect
    from zhang_xue.gpu.kernels import mission_v96_backup
    out=wp.zeros((2,),dtype=wp.int32,device='cpu')
    wp.launch(_d2_13_corner_geometry,1,inputs=[out],device='cpu')
    assert out.numpy().tolist()==[1,0]
    # The backup certificate must use the same exact rounded swept geometry.
    source=inspect.getsource(mission_v96_backup._rollout_safe_v96.func)
    assert '_segment_hits_rounded_rect_xy_v394(' in source


def test_d2_18_failed_step_cannot_apply_disk_penalty_again():
    import inspect
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    from zhang_xue.gpu.kernels.disk_penalty_v388 import _v215_post_reward_disk_excess_open
    source=inspect.getsource(WarpParallelMissionV80.step)
    section=source.split('if disk_weight > 0:',1)[1].split('self._observe(',1)[0]
    assert 'w["post_step_blocked"]' in section
    act=wp.full((1,6,2),1.,dtype=wp.float32,device='cpu')
    battery=wp.full((1,6),100.,dtype=wp.float32,device='cpu')
    reward=wp.zeros(1,dtype=wp.float32,device='cpu')
    comps=wp.zeros((1,8),dtype=wp.float32,device='cpu')
    penalty=wp.zeros(1,dtype=wp.float32,device='cpu')
    post_blocked=wp.full((1,),1,dtype=wp.uint8,device='cpu')
    wp.launch(_v215_post_reward_disk_excess_open,1,
        inputs=[act,battery,reward,comps,penalty,2.,0,post_blocked],device='cpu')
    assert float(reward.numpy()[0])==0.
    assert float(penalty.numpy()[0])==0.


def test_d2_16_dynamic_phy_predictor_clamps_to_soft_wall():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.kernels.phy_motion_v330 import predict_rf_pose_padding_v400
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    b=w.buffers
    positions=wp.zeros((1,7,3),dtype=wp.float32,device='cpu')
    candidates=wp.zeros((1,7,2),dtype=wp.float32,device='cpu')
    rf=wp.zeros((1,7,3),dtype=wp.float32,device='cpu')
    batteries=wp.full((1,7),500.,dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.to_torch(positions)[0,0,:2]=torch.tensor([1195.,-195.])
    wp.to_torch(candidates)[0,0,:2]=torch.tensor([40.,-40.])
    wp.launch(predict_rf_pose_padding_v400,(1,7),inputs=[positions,candidates,batteries,
        blocked,rf,w.network.state,1.,1.,0.,1000.,200.],device='cpu')
    assert rf.numpy()[0,0,:2].tolist()==pytest.approx([1200.,-200.])
