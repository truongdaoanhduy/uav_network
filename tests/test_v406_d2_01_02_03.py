"""V406 D2 first RED/GREEN: active Kahan retirement, wall contact actual kinematics."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_wall_motion_v400 import _move_nominal_force_v400,_move_nominal_force_accel_v400

def world(envs=1):
    return make_one_hop_world_v365(envs=envs,seed=44,device='cpu',hello_frame_bytes=82,
                                   neighbor82_v377=True,learned_ack_power_v392=True,horizon=12)

def launch(w,accel,*,dt=1.):
    b=w.buffers
    kernel=_move_nominal_force_accel_v400 if accel else _move_nominal_force_v400
    wp.launch(kernel,w.envs,inputs=[
        b['positions'],b['velocities'],b['candidates'],b['v_safe'],b['pos_xy'],b['pos_prev_xy'],
        b['battery'],b['battery_comp'],w.network.state,b['failed'],b['unsafe_mask'],
        b['intervention'],b['step_blocked'],dt,200.,0.,8.],device='cpu')

def set_motion(w,initial=(1200.,500.),old_v=(40.,0.),cand=(0.,8.)):
    b=w.buffers
    b['battery'].fill_(10000.)
    b['battery_comp'].zero_()
    b['failed'].zero_()
    b['step_blocked'].zero_()
    b['velocities'].zero_()
    b['candidates'].zero_()
    for name,v in [('positions',initial),('velocities',old_v),('candidates',cand)]:
        for i,x in enumerate(v):
            wp.to_torch(b[name])[0,0,i]=float(x)

@pytest.mark.parametrize('accel',[False,True])
def test_d2_02_decoupled_wall_slide_and_energy(accel):
    w=world()
    set_motion(w)
    before=float(w.buffers['battery'].numpy()[0,0])
    launch(w,accel)
    b=w.buffers
    assert b['positions'].numpy()[0,0,0]==1200.0
    assert b['positions'].numpy()[0,0,1]==pytest.approx(508.,abs=.03)
    assert np.allclose(b['velocities'].numpy()[0,0,:2],[0.,8.],atol=1.e-4)
    assert np.allclose(b['v_safe'].numpy()[0,0,:2],[0.,8.],atol=1.e-4)
    drain=before-float(b['battery'].numpy()[0,0])
    assert drain>100 and drain<1000

@pytest.mark.parametrize('accel',[False,True])
def test_d2_02_reverse_immediately_off_boundary(accel):
    w=world()
    set_motion(w,initial=(1195.,500.),old_v=(40.,0.),cand=(40.,0.))
    launch(w,accel)
    assert w.buffers['positions'].numpy()[0,0,0]==1200.
    assert w.buffers['velocities'].numpy()[0,0,0]==0.
    assert w.buffers['v_safe'].numpy()[0,0,0]==pytest.approx(5.)
    wp.to_torch(w.buffers['candidates'])[0,0,0]=-8.
    launch(w,accel)
    assert w.buffers['positions'].numpy()[0,0,0]==pytest.approx(1192.,abs=.001)
    assert w.buffers['velocities'].numpy()[0,0,0]==pytest.approx(-8.,abs=1.e-5)

@pytest.mark.parametrize('accel',[False,True])
def test_d2_02_wall_hover_energy_not_below_hover(accel):
    w=world()
    set_motion(w,initial=(1200.,500.),old_v=(0.,0.),cand=(8.,0.))
    before=float(w.buffers['battery'].numpy()[0,0])
    launch(w,accel)
    after=float(w.buffers['battery'].numpy()[0,0])
    assert w.buffers['velocities'].numpy()[0,0,0]==0.
    assert w.buffers['v_safe'].numpy()[0,0,0]==0.
    assert before-after==pytest.approx(183.49,abs=.1)

def test_d2_01_correct_active_preflight_with_kahan():
    w=world()
    b=w.buffers
    reserve=float(w.full_step_reserve_j)
    ulp=float(np.spacing(np.float32(reserve)))
    rounded=float(np.nextafter(np.float32(reserve),np.float32(np.inf)))
    b['battery'].fill_(10000.)
    b['battery_comp'].zero_()
    wp.to_torch(b['battery'])[0,0]=rounded
    wp.to_torch(b['battery_comp'])[0,0]=2*ulp
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.075,dtype=torch.float32)
    w.step_radio_power(xy,dest,p,p,ack_power_w=p,strict=True)
    assert b['preflight_retire_v383'].numpy()[0,0]==1
    assert b['battery'].numpy()[0,0]==0
    assert b['battery_comp'].numpy()[0,0]==0
    assert w.network.data['radio_alive'].numpy()[0,0]==0

def test_d2_03_restored_zero_effective_balance_retired():
    w=world()
    b=w.buffers
    b['battery'].fill_(10000.)
    b['battery_comp'].zero_()
    wp.to_torch(b['battery'])[0,0]=1.
    wp.to_torch(b['battery_comp'])[0,0]=1.
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.075,dtype=torch.float32)
    old=b['positions'].numpy()[0,0,:2].copy()
    w.step_radio_power(xy,dest,p,p,ack_power_w=p,strict=True)
    assert b['preflight_retire_v383'].numpy()[0,0]==1
    assert b['battery'].numpy()[0,0]==0
    assert np.array_equal(b['positions'].numpy()[0,0,:2],old)
