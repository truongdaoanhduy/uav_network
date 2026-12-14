"""V394 domain-1 focused CPU regressions: keep original V394 git worktree unchanged."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.battery_debit_v388 import debit_battery_v388
from zhang_xue.gpu.kernels.mission_v80_shield_math import _geom_physical_flags_v80


def test_d1_04_observation_does_not_alias_reused_warp_scratch():
    import torch
    from tests.test_v332_zhang3_obstacle50_cpu import _world
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    world = _world(envs=1)
    pos = wp.to_torch(world.buffers['positions'])
    buildings = wp.to_torch(world.build_wp)
    buildings[:, :2] = -1000.
    buildings[0, :4] = torch.tensor([200., 200., 10., -10.])
    pos[0, 0, :2] = torch.tensor([200., 190.])
    old = obstacle3_from_world_v332(world, learner_device='cpu')
    expected = old.clone()
    pos[0, 0, :2] = torch.tensor([190., 200.])
    new = obstacle3_from_world_v332(world, learner_device='cpu')
    assert not torch.equal(new, expected), 'Test scenario must change observed triple'
    torch.testing.assert_close(old, expected, rtol=0, atol=0)


def test_d1_02_reserve_includes_listening_and_ack_sidecars():
    from zhang_xue.mobility.rotary_energy import (steady_full_step_reserve_j,
        accel_full_step_reserve_v393_j, rf_pa_dc_power_w)
    base = steady_full_step_reserve_j(40., 1., 0.1)
    bound = steady_full_step_reserve_j(40., 1., 0.1,
        radio_listen_power_w=.25, ack_sidecar_slots=8, ack_max_power_w=.1)
    assert bound - base == pytest.approx(.25 + 8 * rf_pa_dc_power_w(.1))
    accel = accel_full_step_reserve_v393_j(40., 8., 1., .1,
        radio_listen_power_w=.25, ack_sidecar_slots=8, ack_max_power_w=.1)
    assert accel > bound


def test_d1_02_retirement_writeoff_preserves_compensated_battery():
    from zhang_xue.gpu.kernels.energy_preflight_v383 import commit_retirement_v383
    battery = wp.array(np.array([[100.]],np.float32),device='cpu')
    comp = wp.array(np.array([[.125]],np.float32),device='cpu')
    block = wp.zeros(1,dtype=wp.uint8,device='cpu')
    retire = wp.array(np.array([[1]],np.uint8),device='cpu')
    writeoff = wp.zeros((1,1),dtype=wp.float32,device='cpu')
    wp.launch(commit_retirement_v383,dim=(1,1), inputs=[battery,comp,block,retire,writeoff],device='cpu')
    assert float(writeoff.numpy()[0,0]) == pytest.approx(99.875,abs=1.e-6)
    assert float(battery.numpy()[0,0]) == 0.


@wp.kernel
def _probe_d1_20(battery:wp.array2d(dtype=wp.float32),
                 comp:wp.array2d(dtype=wp.float32), amount:float):
    from_place = wp.tid()
    debit_battery_v388(battery,comp,from_place,0,amount)


def test_d1_20_negative_energy_cannot_charge_a_dead_or_live_uav():
    battery=wp.array(np.array([[100.]],np.float32),device='cpu')
    comp=wp.array(np.array([[.05]],np.float32),device='cpu')
    wp.launch(_probe_d1_20,dim=1,inputs=[battery,comp,-50.],device='cpu')
    assert float(battery.numpy()[0,0])==pytest.approx(100.)
    assert float(comp.numpy()[0,0])==pytest.approx(.05,abs=1e-7)
    wp.launch(_probe_d1_20,dim=1,inputs=[battery,comp,0.],device='cpu')
    assert float(battery.numpy()[0,0])==pytest.approx(100.)


def test_d1_22_cylinder_five_tuple_xy_segment_is_supported():
    from zhang_xue.environment.rect_geometry_v234 import building_segment_hits
    assert building_segment_hits((0.,0.),(100.,0.),(50.,0.,10.,75.,0.))


def test_d1_08_cpu_scene_v240_circle_and_blackout_nonrandom_sizes():
    from zhang_xue.environment.random_scene_v230 import generate_scene, SPAWNS_XY
    rng = np.random.default_rng(44)
    buildings, blacks, radius = generate_scene(
        rng, num_buildings=3, num_blackouts=2,
        randomize_sizes=False, blackout_shape='manhattan',
        obstacle_shape='circle', spawn_xy=np.asarray(SPAWNS_XY),
        scene_v240=True)
    assert len(buildings) == 3 and len(blacks) == 2
    assert radius == 3


def test_d1_15_selective_reset_clears_expiry_low_segment():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    n=WarpCompressedRadioNetworkV67(2,num_uavs=3,grid_w=2,device='cpu',routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    n.data['q_expiry'].fill_(12345)
    n.reset(np.array([True,False]))
    assert np.all(n.data['q_expiry'].numpy()[0,:,:n.dims.q_cap]==0), 'old expiry retained in reset world'
    assert np.all(n.data['q_expiry'].numpy()[1,:,:n.dims.q_cap]==12345), 'non-reset world altered'


def test_d1_05_no_shield_bounded_padding_area_and_outside_penalty():
    from tests.test_v284_zhang_penalty_no_shield import setup_world
    w,pos,_=setup_world('cpu')
    pos[0,0,0]=-300.
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
           wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    assert float(pos[0,0,0])==-200.
    assert int(w.buffers['zhang_violations'].numpy()[0,2])==1


def test_d1_08_warp_scene_v240_circle_matches_gcs_and_bounds_cpu():
    from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
    d='cpu';nb=3;nbo=2
    done=wp.array(np.array([1],np.uint8),device=d)
    eps=wp.array(np.array([1],np.int32),device=d)
    build=wp.zeros((nb,4),dtype=wp.float32,device=d)
    blacks=wp.zeros((nbo,3),dtype=wp.int32,device=d)
    launch=wp.zeros((1,6,2),dtype=wp.float32,device=d)
    errors=wp.zeros(1,dtype=wp.uint8,device=d)
    wp.launch(reset_random_scene_v230,dim=1,inputs=[done,eps,build,blacks,launch,errors,
        nb,nbo,44,0,0,1,150.,0,100,140,1],device=d)
    assert errors.numpy().tolist()==[0],errors.numpy().tolist()
    for cx,cy,r,_ in build.numpy():
        assert cx >= r+10. and cy>=r+10. and cx<=990.-r and cy<=990.-r
        assert np.hypot(cx,cy)>=160.+r
    for cx,cy,rcells in blacks.numpy():
        assert np.hypot((cx+.5)*50.,(cy+.5)*50.)>=155.+rcells*50.


def test_d1_08_warp_many_scene_v240_circle_geometry_cpu():
    from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
    E=64;nb=3;nbo=2;d='cpu'
    eps=wp.array(np.arange(1,E+1,dtype=np.int32),device=d)
    build=wp.zeros((E*nb,4),dtype=wp.float32,device=d)
    black=wp.zeros((E*nbo,3),dtype=wp.int32,device=d)
    launch=wp.zeros((E,6,2),dtype=wp.float32,device=d)
    error=wp.zeros(E,dtype=wp.uint8,device=d)
    wp.launch(reset_random_scene_v230,E,inputs=[wp.ones(E,dtype=wp.uint8,device=d),
        eps,build,black,launch,error,nb,nbo,44,0,0,1,150.,0,100,140,1],device=d)
    assert not np.any(error.numpy()), ('failed worlds',np.flatnonzero(error.numpy()))
    B=build.numpy().reshape(E,nb,4);BO=black.numpy().reshape(E,nbo,3)
    assert np.all(B[...,0] >= B[...,2]+10.)
    assert np.all(B[...,1] >= B[...,2]+10.)
    assert np.all(B[...,0] <= 990.-B[...,2])
    assert np.all(B[...,1] <= 990.-B[...,2])
    assert np.all(np.hypot(B[...,0],B[...,1])>=160.+B[...,2])
    assert np.all(np.hypot((BO[...,0]+.5)*50.,(BO[...,1]+.5)*50.)>=155.+BO[...,2]*50.)


def test_d1_09_gpu_reset_respects_fixed_initialization_on_v240_cpu():
    from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
    done=wp.ones(1,dtype=wp.uint8,device='cpu')
    eps=wp.array(np.array([2],np.int32),device='cpu')
    build=wp.zeros((3,4),dtype=wp.float32,device='cpu')
    black=wp.zeros((2,3),dtype=wp.int32,device='cpu')
    launch=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    error=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.launch(reset_random_scene_v230,1,inputs=[done,eps,build,black,launch,error,
        3,2,44,0,2,0,150.,1,100,140,1],device='cpu')
    assert error.numpy().tolist()==[0]
    want=np.array([[90.+120.*u,110.+30.*(u%2)] for u in range(6)],np.float32)
    np.testing.assert_array_equal(launch.numpy()[0],want)


def test_d1_09_gpu_reset_guard_rejects_invalid_episode_counter():
    from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
    done=wp.ones(1,dtype=wp.uint8,device='cpu')
    eps=wp.array(np.array([524287],np.int32),device='cpu')
    build=wp.zeros((1,4),dtype=wp.float32,device='cpu')
    black=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    launch=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    error=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.launch(reset_random_scene_v230,1,inputs=[done,eps,build,black,launch,error,
        1,1,44,0,2,0,150.,1,100,140,1],device='cpu')
    assert error.numpy().tolist()==[4]


def test_d1_11_disk_excess_respects_blocked_world():
    from zhang_xue.gpu.kernels.disk_penalty_v388 import _v215_post_reward_disk_excess_open
    act=wp.ones((1,6,2),dtype=wp.float32,device='cpu')
    reward=wp.zeros(1,dtype=wp.float32,device='cpu')
    comps=wp.zeros((1,8),dtype=wp.float32,device='cpu')
    disk=wp.array(np.array([9.5],np.float32),device='cpu')
    blocked=wp.ones(1,dtype=wp.uint8,device='cpu')
    wp.launch(_v215_post_reward_disk_excess_open,1,inputs=[
        act,wp.ones((1,6),dtype=wp.float32,device='cpu'),reward,comps,disk,1.,0,blocked],device='cpu')
    assert float(disk.numpy()[0])==0.


def test_d1_11_disk_excess_does_not_penalize_dead_uav():
    from zhang_xue.gpu.kernels.disk_penalty_v388 import _v215_post_reward_disk_excess_open
    act=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    wp.to_torch(act)[0,0,:]=1.
    battery=wp.zeros((1,6),dtype=wp.float32,device='cpu')
    reward=wp.zeros(1,dtype=wp.float32,device='cpu')
    comps=wp.zeros((1,8),dtype=wp.float32,device='cpu')
    disk=wp.zeros(1,dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.launch(_v215_post_reward_disk_excess_open,1,inputs=[
        act,battery,reward,comps,disk,1.,0,blocked],device='cpu')
    assert float(disk.numpy()[0])==float(reward.numpy()[0])==0.


def test_d1_12_legacy_failed_world_mover_has_no_side_effect():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.kernels.mission_v79_kernels import _move_v79
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers;n=w.network
    b['failed'].fill_(1);b['v_safe'].fill_(7.)
    b['intervention'].fill_(3.)
    wp.launch(_move_v79,dim=1,inputs=[b['positions'],b['velocities'],b['candidates'],b['v_safe'],b['pos_xy'],
        b['battery'],b['battery_comp'],w.build_wp,len(w.buildings),w.b_stride,n.state,b['failed'],
        b['safety_reason'],b['unsafe_mask'],b['intervention'],40.,8.,50.,1.],device='cpu')
    assert np.all(b['v_safe'].numpy()==7.)
    assert float(b['intervention'].numpy()[0])==0.


def test_d1_14_obstacle_adapter_accepts_15_rectangles_with_10_output_slots():
    from types import SimpleNamespace
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    positions=wp.zeros((1,6,3),dtype=wp.float32,device='cpu')
    buildings=np.zeros((15,4),np.float32)
    buildings[:,:2]=300.;buildings[:,2]=10.;buildings[:,3]=-10.
    w=SimpleNamespace(envs=1,device='cpu',b_stride=15,
        params=SimpleNamespace(num_buildings=15,rectangular_buildings=True,fov_radius_m=100.,neighbor82_v377=True),
        buffers={'positions':positions,'battery':wp.ones((1,6),dtype=wp.float32,device='cpu')},build_wp=wp.array(buildings,device='cpu'),
        _launch=lambda kernel,dim,inputs:wp.launch(kernel,dim,inputs=inputs,device='cpu'))
    got=obstacle3_from_world_v332(w,learner_device='cpu')
    assert got.shape==(1,6,30)


def test_d1_14_circular_building_kernel_uses_radial_edge_not_negative_hy():
    from zhang_xue.gpu.zhang_obstacle3_v332 import _obstacle3_v385
    p=np.zeros((1,6,3),np.float32);p[0,0,:2]=(500.,500.)
    b=np.array([[555.,500.,45.,75.]],np.float32)
    o=wp.zeros((1,6,30),dtype=wp.float32,device='cpu')
    wp.launch(_obstacle3_v385,(1,6),inputs=[wp.array(p,device='cpu'),wp.array(b,device='cpu'),o,1,1,100.,1000.],device='cpu')
    assert float(o.numpy()[0,0,0])==pytest.approx(.01,abs=1.e-6)


def test_d1_21_legacy_post_mac_retirement_is_fail_closed():
    from zhang_xue.gpu.kernels.mission_energy_v252 import commit_retirement_v252
    with pytest.raises(RuntimeError,match='post-MAC|snapshot_preflight'):
        commit_retirement_v252()


def test_d1_10_import_energy_modules_without_warp_installed():
    import subprocess,sys,os
    code='''import sys,importlib
sys.modules['warp']=None
mods=['propulsion_energy_v393','energy_preflight_v383','radio_energy_v383','ack_rf_v383']
for module in mods:
    importlib.import_module('zhang_xue.gpu.kernels.'+module)
'''
    env=os.environ.copy();env['PYTHONPATH']='.:src:research/zhang_xue/src'
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=env,cwd=os.getcwd())
    assert result.returncode==0,result.stdout+result.stderr


def test_d1_15_legacy_reset_consumes_first_mac_rng_draw():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    n=WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,device='cpu',routing_profile='legacy',seed=44)
    MASK=(1<<64)-1
    def mix(x):
        x=((x^(x>>30))*0xBF58476D1CE4E5B9)&MASK
        x=((x^(x>>27))*0x94D049BB133111EB)&MASK
        return x^(x>>31)
    episode=int(n.data['episode'].numpy()[0])
    r=0;e=0
    seed_domain=mix(44^0x4D41435F76323531)
    raw=mix((((episode<<32)|(e<<5)|r)^seed_domain)&MASK)
    expected=(raw+0x9E3779B97F4A7C15)&MASK
    assert int(n.data['rng'].numpy()[e,r])==expected


def test_d1_19_zhang_collision_and_border_weights_are_configurable():
    from dataclasses import replace
    from tests.test_v284_zhang_penalty_no_shield import setup_world
    w,pos,b=setup_world('cpu')
    w.params=replace(w.params,zhang_omega3=45.,zhang_omega4=25.)
    pos[0,1,:2]=pos[0,0,:2]
    pos[1,0,0]=1001.
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
        wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    penalties=w.buffers['reward_components'].numpy()[:,4]
    assert float(penalties[0])==pytest.approx(-90.,abs=.001)
    assert float(penalties[1])==pytest.approx(-25.,abs=.001)


def test_d1_13_rounded_rectangle_margin_exact_diagonal_gap_cpu():
    from zhang_xue.environment.rect_geometry_v234 import building_segment_hits
    b=(500.,500.,10.,-10.)
    assert not building_segment_hits((511.7,511.7),(511.7,511.7),b,margin=2.)
    assert building_segment_hits((511.3,511.3),(511.3,511.3),b,margin=2.)


@wp.kernel
def _probe_d1_13_gpu_geometry(out:wp.array(dtype=wp.int32),b:wp.array2d(dtype=wp.float32)):
    out[0]=_geom_physical_flags_v80(511.7,511.7,0.,0.,b,1,1.,0)
    out[1]=_geom_physical_flags_v80(511.3,511.3,0.,0.,b,1,1.,0)


def test_d1_13_rounded_rectangle_gpu_physical_flags_cpu():
    b=wp.array(np.array([[500.,500.,10.,-10.]],np.float32),device='cpu')
    out=wp.zeros(2,dtype=wp.int32,device='cpu')
    wp.launch(_probe_d1_13_gpu_geometry,1,inputs=[out,b],device='cpu')
    assert out.numpy().tolist()==[0,2]


@wp.kernel
def _probe_d1_13_wall_tolerance(out:wp.array(dtype=wp.int32),b:wp.array2d(dtype=wp.float32)):
    out[0]=_geom_physical_flags_v80(990.000061,500.,0.,0.,b,0,1.,0)
    out[1]=_geom_physical_flags_v80(990.000244,500.,0.,0.,b,0,1.,0)


def test_d1_13_wall_tolerance_fp32_matches_one_ulp():
    b=wp.zeros((1,4),dtype=wp.float32,device='cpu')
    out=wp.zeros(2,dtype=wp.int32,device='cpu')
    wp.launch(_probe_d1_13_wall_tolerance,1,inputs=[out,b],device='cpu')
    assert out.numpy().tolist()==[0,1]


def test_d1_16_velocity_zeros_on_final_battery_exhaustion():
    from dataclasses import replace
    from tests.test_v284_zhang_penalty_no_shield import setup_world
    import torch
    w,pos,_=setup_world('cpu')
    w.params=replace(w.params,energy_full_step_preflight=False)
    velocity=wp.to_torch(w.buffers['velocities'])
    velocity[0,0,:]=torch.tensor([15.,0.])
    battery=wp.to_torch(w.buffers['battery'])
    battery[0,0]=100.
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
        wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    assert float(battery[0,0])==0.
    assert velocity[0,0,:].tolist()==[0.,0.]
