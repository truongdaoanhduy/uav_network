"""Eq.(1) Zhang force->acceleration->velocity; preserve simulator safety limits."""
from pathlib import Path
import math
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.kernels.mission_v80_shield import _candidate_v80
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

SCENARIO=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def decode_on_warp(actions, prior, device, mode):
    wp.init()
    a=torch.as_tensor(actions,dtype=torch.float32,device=device).reshape(1,-1,2)
    v=torch.as_tensor(prior,dtype=torch.float32,device=device).reshape(1,-1,2)
    out=torch.zeros_like(v)
    assert a.shape==(1,6,2)
    wp.launch(_candidate_v80,dim=(1,6),inputs=[wp.from_torch(a),wp.from_torch(v),wp.from_torch(out),1.,15.,5.,0,mode],device=device)
    return out.cpu().numpy()[0]


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_zhang_force_eq1_zero_force_inertia_and_gradient_continuity(device):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    a=np.zeros((6,2),dtype='float32')
    prev=np.array([[10.,0.],[0.,10.],[-4.,1.],[0.,0.],[14.,0.],[1.,1.]],dtype='float32')
    got=decode_on_warp(a,prev,device,3)
    np.testing.assert_allclose(got,prev,atol=1e-6)
    old=decode_on_warp(a,prev,device,0)
    assert old[0,0] < 10.0 # target-velocity legacy brakes on zero action
    a[0]=[0.5,0];a[1]=[-0.5,0];a[2]=[1,1];a[3]=[1,0]
    got=decode_on_warp(a,prev,device,3)
    np.testing.assert_allclose(got[0],[12.5,0],atol=1e-5)
    np.testing.assert_allclose(got[1],[-2.5,10],atol=1e-5)
    norm=5/math.sqrt(2)
    np.testing.assert_allclose(got[2],[-4.+norm,1.+norm],atol=1e-5)
    np.testing.assert_allclose(got[3],[5,0],atol=1e-5)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_zhang_force_respects_a_max_and_v_max_in_randomized_batch(device):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    rng=np.random.default_rng(44)
    for i in range(35):
        a=rng.uniform(-1,1,(6,2)).astype('float32')
        v=rng.uniform(-15,15,(6,2)).astype('float32')
        v*=np.minimum(1.,15./np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9))
        actual=decode_on_warp(a,v,device,3)
        desired=v+5*a/np.maximum(1.,np.linalg.norm(a,axis=1,keepdims=True))
        expected=desired*np.minimum(1.,15/np.maximum(np.linalg.norm(desired,axis=1,keepdims=True),1e-9))
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
        assert np.max(np.linalg.norm(actual,axis=1)) <=15.0001
        assert np.max(np.linalg.norm(actual-v,axis=1))<=5.0001


def test_opt_in_force_is_world_param_and_does_not_change_legacy_default(monkeypatch):
    monkeypatch.delenv('UAV_V218_ACCEL_MODE',raising=False)
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=2,device='cpu',seed=44,zhang_force_action=True,emit_pooled_observation=False)
    q=GPUWorldV80Params.from_yaml(SCENARIO,envs=2,device='cpu',seed=44)
    assert p.zhang_force_action and not q.zhang_force_action
    w=WarpParallelMissionV80(p)
    from zhang_xue.gpu.state_v67 import wp
    cont=torch.ones((2,6,2),dtype=torch.float32)*0.3
    disc=torch.zeros((2,6),dtype=torch.int32)
    w.step(wp.from_torch(cont),wp.from_torch(disc))
    assert torch.isfinite(wp.to_torch(w.buffers['reward'])).all()
    assert torch.linalg.vector_norm(wp.to_torch(w.buffers['velocities']),dim=-1).max()<=15.0001
    assert torch.equal(wp.to_torch(w.buffers['obs'])[...,14:514],torch.zeros((2,6,500)))


def test_no_conflicting_force_and_legacy_acceleration_env(monkeypatch):
    monkeypatch.setenv('UAV_V218_ACCEL_MODE','1')
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=1,device='cpu',seed=44,zhang_force_action=True)
    w=WarpParallelMissionV80(p)
    cont=torch.zeros((1,6,2));disc=torch.zeros((1,6),dtype=torch.int32)
    with pytest.raises(ValueError,match='Zhang force'):
        w.step(wp.from_torch(cont),wp.from_torch(disc))
