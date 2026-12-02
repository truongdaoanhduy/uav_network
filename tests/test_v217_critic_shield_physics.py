"""V217 targeted regressions for action-ray Q gradient and acceleration diagnostic.

These are CPU mathematical unit gates; real GPU gates run separately on Warp.
Never substitute their results for actual trained-critic or real-physics evidence.
"""
from __future__ import annotations
import math,numpy as np,pytest,torch
from scripts.gpu.v217_critic_null_gradient import q_of,diagnostic
from scripts.gpu.v217_physics_three_stage import clamp_reference_numpy
from zhang_xue.gpu.v215_disk_math import square_to_disk

@pytest.mark.parametrize('signs',[(1,1),(-1,-1),(-1,1),(1,-1)])
def test_disk_alias_and_acceleration_same_ray(signs):
    sx,sy=signs
    a=np.array((.8*sx,.8*sy),dtype=np.float32)
    b=np.array((1.*sx,1.*sy),dtype=np.float32)
    np.testing.assert_allclose(square_to_disk(a,0),square_to_disk(b,0),rtol=0,atol=1e-7)
    previous=np.zeros((8,6,2),dtype=np.float64)
    np.testing.assert_allclose(
       clamp_reference_numpy(previous,np.broadcast_to(a,(8,6,2))),
       clamp_reference_numpy(previous,np.broadcast_to(b,(8,6,2))),atol=2e-6)
    c=np.array((.25*sx,.25*sy),dtype=np.float32)
    d=np.array((.5*sx,.5*sy),dtype=np.float32)
    assert np.linalg.norm((square_to_disk(c,0)-square_to_disk(d,0))*15)>5
    np.testing.assert_allclose(
       clamp_reference_numpy(previous,np.broadcast_to(c,(8,6,2))),
       clamp_reference_numpy(previous,np.broadcast_to(d,(8,6,2))),atol=2e-6)
    # Positive control: subcap action magnitudes differ physically.
    e=np.array((.05*sx,.05*sy),dtype=np.float32)
    f=np.array((.12*sx,.12*sy),dtype=np.float32)
    assert np.linalg.norm(clamp_reference_numpy(previous,np.broadcast_to(e,(8,6,2)))-clamp_reference_numpy(previous,np.broadcast_to(f,(8,6,2))))>.1

def test_critic_joint_action_substitution_no_cross_agent_leak():
    class FakeCritic(torch.nn.Module):
        def forward(self,x):
            assert x.shape[1]==3318+12
            return x[:,-12+4:-12+6].sum(-1,keepdim=True)
    c=FakeCritic()
    st=torch.zeros(4,3318)
    acts=torch.ones(4,6,2)
    probe=torch.tensor([[.4,.3]]*4,requires_grad=True)
    v=q_of(c,st,acts,2,probe)
    torch.testing.assert_close(v,torch.full((4,),.7))
    torch.testing.assert_close(torch.autograd.grad(v.sum(),probe)[0],torch.ones_like(probe))

def test_q_spurious_gradient_oracle_is_detectable():
    class LinearCritic(torch.nn.Module):
        def forward(self,x):
            return x[:,-12:-11]+x[:,-11:-10]
    state=torch.zeros(32,3318)
    acts=torch.zeros(32,6,2)
    q=LinearCritic()
    a=torch.tensor([[.8,.8]]*32)
    b=torch.tensor([[1.,1.]]*32)
    assert torch.allclose(q_of(q,state,acts,0,b)-q_of(q,state,acts,0,a),torch.full((32,),.4))
    mid=torch.full((32,2),.9,requires_grad=True)
    grad=torch.autograd.grad(q_of(q,state,acts,0,mid).sum(),mid)[0]
    central=(q_of(q,state,acts,0,mid.detach()+1e-3)-
             q_of(q,state,acts,0,mid.detach()-1e-3))/(2e-3)
    assert torch.allclose(grad.sum(-1),central,rtol=1e-4,atol=1e-4)
    # Accurate autograd gradient can still be physically spurious.
    assert torch.all(grad.sum(-1)>0.1)

def test_quadrant_analytic_bad_inputs_fail_fast():
    with pytest.raises(ValueError):
        clamp_reference_numpy(np.zeros((1,2)),np.array([[.5,.1,.1]]))
