"""TDD for V395 A-05 swept collisions, A-06/E-06 retired obstacle, E-02 seed."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284, _extra_swept_penalty_v306


def _geo(pos, prev, battery, rect=None):
    pos=np.asarray(pos,dtype=np.float32).reshape(1,6,3)
    prev=np.asarray(prev,dtype=np.float32).reshape(1,6,2)
    battery=np.asarray(battery,dtype=np.float32).reshape(1,6)
    buildings=np.array([rect if rect is not None else (500.,500.,8.,-8.)],np.float32)
    return dict(pos=wp.array(pos,device='cpu'),prev=wp.array(prev,device='cpu'),
        battery=wp.array(battery,device='cpu'),build=wp.array(buildings,device='cpu'),
        reward=wp.zeros(1,dtype=wp.float32,device='cpu'),
        comp=wp.zeros((1,8),dtype=wp.float32,device='cpu'),
        reason=wp.zeros(1,dtype=wp.uint8,device='cpu'),
        counts=wp.zeros((1,3),dtype=wp.int32,device='cpu'),
        blocked=wp.zeros(1,dtype=wp.uint8,device='cpu'))


def _check_endpoint(d,n_buildings=0):
    wp.launch(_zhang_penalty_v284,1,inputs=[d['pos'],d['battery'],d['build'],
        n_buildings,1,50.,d['reward'],d['comp'],d['reason'],d['counts'],
        d['blocked'],30.,20.],device='cpu')


def _check_sweep(d,n_buildings=0):
    wp.launch(_extra_swept_penalty_v306,1,inputs=[d['pos'],d['prev'],d['battery'],d['build'],
        n_buildings,1,50.,d['reward'],d['comp'],d['reason'],d['counts'],
        d['blocked'],30.],device='cpu')


def test_a05_v395_neighbor82_swept_enabled_without_mutating_legacy_zhang():
    new=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,
        neighbor82_v377=True,learned_ack_power_v392=True)
    old=make_one_hop_world_v365(envs=1,seed=44)
    assert new.params.swept_penalty_optin is True
    assert old.params.swept_penalty_optin is False


def test_a05_building_corner_tunneling_detected_even_when_both_endpoints_outside():
    end=[[515.,490.,100.],[900.,900.,100.],[1000.,800.,100.],[800.,1000.,100.],[900.,1000.,100.],[1000.,900.,100.]]
    start=[[485.,510.],[900.,900.],[1000.,800.],[800.,1000.],[900.,1000.],[1000.,900.]]
    d=_geo(end,start,[10000.,0.,0.,0.,0.,0.],rect=(500.,500.,7.,-7.))
    _check_endpoint(d,n_buildings=1)
    assert d['counts'].numpy()[0,0]==0
    _check_sweep(d,n_buildings=1)
    assert d['counts'].numpy()[0,0]==1
    assert d['reward'].numpy()[0]==pytest.approx(-30.)
    assert int(d['reason'].numpy()[0])&2


def test_a05_pair_tunneling_while_endpoint_distance_above_50():
    end=[[500.,500.,100.],[465.,545.,100.],[900.,900.,100.],[1000.,800.,100.],[800.,1000.,100.],[900.,1000.,100.]]
    start=[[465.,500.],[500.,545.],[900.,900.],[1000.,800.],[800.,1000.],[900.,1000.]]
    d=_geo(end,start,[1000.,1000.,0.,0.,0.,0.])
    _check_endpoint(d)
    assert d['counts'].numpy()[0,1]==0
    _check_sweep(d)
    assert d['counts'].numpy()[0,1]==2
    assert d['reward'].numpy()[0]==pytest.approx(-60.)


def test_a06_e06_dead_drone_at_airborne_xy_not_penalized_as_collision():
    end=[[500.,500.,100.],[510.,500.,100.],[900.,900.,100.],[1000.,800.,100.],[800.,1000.,100.],[900.,1000.,100.]]
    prev=[row[:2] for row in end]
    d=_geo(end,prev,[0.,1000.,0.,0.,0.,0.])
    _check_endpoint(d)
    assert d['counts'].numpy()[0,1]==0, 'Dead UAV must not be a collision obstacle'
    assert (int(d['reason'].numpy()[0])&4)==0
    assert d['reward'].numpy()[0]==pytest.approx(0.)
    # Live pair at same XY DOES count; do not disable collision safety.
    d2=_geo(end,prev,[1000.,1000.,0.,0.,0.,0.])
    _check_endpoint(d2)
    assert d2['counts'].numpy()[0,1]==2
    assert d2['reward'].numpy()[0]==pytest.approx(-60.)


def test_a06_swept_skips_retired_peer_without_ghost_crossing():
    end=[[500.,500.,100.],[570.,500.,100.],[900.,900.,100.],[1000.,800.,100.],[800.,1000.,100.],[900.,1000.,100.]]
    start=[[500.,500.],[430.,500.],[900.,900.],[1000.,800.],[800.,1000.],[900.,1000.]]
    d=_geo(end,start,[0.,1000.,0.,0.,0.,0.])
    _check_endpoint(d)
    assert d['counts'].numpy()[0,1]==0
    _check_sweep(d)
    assert d['counts'].numpy()[0,1]==0
    assert float(d['reward'].numpy()[0])==pytest.approx(0.)


def test_e02_reset_seed_after_rollout_is_bitwise_reproducible_and_none_progresses():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    env=WarpOneHopZeroSyncAdapter(num_envs=2,seed=44,device='cpu',horizon=18,learned_ack_power_v392=True)
    def snapshot():
        names=('positions','truth','battery','episode_id','episode_step','v288_prev_ignorance')
        return {k:env.world.buffers[k].numpy().copy() for k in names}
    obs1=env.reset(seed=4242).clone(); snap1=snapshot()
    a=torch.zeros((2,6,5),dtype=torch.float32)
    d=torch.zeros((2,6),dtype=torch.int32)
    outcomes1=[]
    for _ in range(3):
        _,reward,_,_,_,_=env.step(a,d,auto_reset=False)
        outcomes1.append(reward.clone())
    obs2=env.reset(seed=4242).clone(); snap2=snapshot()
    assert torch.equal(obs1,obs2)
    for k in snap1:np.testing.assert_array_equal(snap1[k],snap2[k],err_msg=k)
    outcomes2=[]
    for _ in range(3):
        _,reward,_,_,_,_=env.step(a,d,auto_reset=False)
        outcomes2.append(reward.clone())
    for x,y in zip(outcomes1,outcomes2):torch.testing.assert_close(x,y,rtol=0,atol=0)
    ep_before=snapshot()['episode_id']
    env.reset()
    assert (env.world.buffers['episode_id'].numpy()>ep_before).all()
    assert (env.world.buffers['episode_step'].numpy()==0).all()


def test_a05_production_warp_dispatch_launches_endpoint_then_swept_automatically():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    names=[]
    original=w._launch
    def trace(kernel,dim,inputs):
        names.append(kernel.__name__)
        return original(kernel,dim,inputs)
    w._launch=trace
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1,dtype=torch.float32)
    w.step_radio_power(xy,dst,power,power)
    assert '_zhang_penalty_v284' in names
    assert '_extra_swept_penalty_v306' in names
    assert names.index('_extra_swept_penalty_v306')>names.index('_zhang_penalty_v284')
    np.testing.assert_allclose(
        w.buffers['reward_components'].numpy().sum(-1),
        w.buffers['reward'].numpy(),rtol=5e-5,atol=2e-4)
