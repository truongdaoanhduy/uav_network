"""V241: strict duplicate-free targets, disjoint obstacle/blackout, and real PHY math.

These are genuine Warp kernels, not a plotting simulation. CUDA tests run when
available; CUDA absence on the connected Ubuntu Sandbox is a SKIP, not PASS.
"""
from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.kernels.phy_v67 import (
    G0_1M,compute_channel_gain_v67,compute_channel_gain_v67_np,
)
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.environment.rect_geometry_v234 import segment_box_hit,contains_building_xy

ROOT=Path(__file__).resolve().parents[1]
SCENE=ROOT/'research/zhang_xue/configs/scenario_v241_strict_nonoverlap.yaml'


def _make_world(device: str,envs: int,seed: int):
    p=GPUWorldV80Params.from_yaml(SCENE,envs=envs,device=device,seed=seed)
    return WarpParallelMissionV80(p)


def assert_geometry(w):
    E=w.envs
    b=w.build_wp.numpy().reshape(E,15,4)
    bo=w.blackout_wp.numpy().reshape(E,7,3)
    u=w.buffers['positions'].numpy()[:,:6,:]
    legal=w.buffers['target_legal_mask'].numpy()
    truth=w.buffers['truth'].numpy()
    reservoir=w.buffers['target_reservoir'].numpy()
    assert not w.buffers['failed'].numpy().any()
    assert not w.buffers['geometry_error'].numpy().any()
    assert (truth.sum(1)==30).all()
    for e in range(E):
        assert len(set(map(int,reservoir[e])))==30
        assert np.array_equal(np.flatnonzero(truth[e]),np.sort(reservoir[e]))
        assert legal[e,reservoir[e]].all()
        all_targets=np.flatnonzero(truth[e])
        x=(all_targets%20+.5)*50.;y=(all_targets//20+.5)*50.
        assert np.all(x*x+y*y>=201.**2)
        assert np.linalg.norm(u[e,:,:2],axis=1).max()<=150.+1e-4
        assert all(np.linalg.norm(u[e,i,:2]-u[e,j,:2])>50. for i in range(6) for j in range(i))
        for v in b[e]:
            assert 70-1e-4<=2*v[2]<=120+1e-4
            assert 80-1e-4<=-2*v[3]<=140+1e-4
            assert not any(contains_building_xy(px,py,v) for px,py in zip(x,y))
            # footprint vs launch region; closest rectangle point to GCS >=160m
            assert math.hypot(max(v[0]-v[2],0.),max(v[1]+v[3],0.))>=160.-1e-3
        for i in range(15):
            for j in range(i):
                bi,bj=b[e,i],b[e,j]
                # no rectangle intersection, with a 20m clearance if close in both axes
                assert (abs(bi[0]-bj[0])>=bi[2]+bj[2]+19.999 or
                        abs(bi[1]-bj[1])>=-bi[3]-bj[3]+19.999)
        for i in range(7):
            ix,iy,r=bo[e,i]
            assert 100<=r<=140
            mx=(ix+.5)*50.;my=(iy+.5)*50.
            assert math.hypot(mx,my)>=r+155.-1e-4
            for j in range(i):
                jx,jy,rj=bo[e,j];ox=(jx+.5)*50.;oy=(jy+.5)*50.
                assert math.hypot(mx-ox,my-oy)>=r+rj-1e-4
    return b,bo,u,truth


@pytest.mark.parametrize('seed',[44,45,46,47,48,49])
def test_warp_cpu_no_overlap_seed(seed):
    w=_make_world('cpu',32,seed)
    assert_geometry(w)
    w.reset()
    assert_geometry(w)


def test_target_algorithm_r_samples_all_legal_without_replacement():
    # The sample is mathematically a subset of the legal cells, not a sample
    # with replacement that might eventually exhaust an arbitrary 300 attempts.
    w=_make_world('cpu',128,44)
    for _ in range(3):
        assert_geometry(w)
        assert (w.buffers['target_legal_mask'].numpy().sum(1)>=30).all()
        w.reset()
    assert_geometry(w)


def _phy_world_on_device(device:str,pos_arr:np.ndarray,build:np.ndarray,blackout:np.ndarray):
    pos=wp.array(pos_arr,dtype=wp.float32,device=device)
    b=wp.array(build,dtype=wp.float32,device=device)
    bo=wp.array(blackout,dtype=wp.int32,device=device)
    alive=wp.array(np.ones((1,7),dtype=np.uint8),dtype=wp.uint8,device=device)
    gain=wp.zeros((1,7,7),dtype=wp.float32,device=device)
    wp.launch(compute_channel_gain_v67,dim=(1,7),inputs=[
        pos,alive,b,bo,gain,7,2,1,3,20,50.0,1,12.0,2,1,2
    ],device=device)
    return gain.numpy()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_exact_geometry_affects_rf_attenuation_but_not_fspl_formula(device):
    if device=='cuda:0':
        pytest.importorskip('torch')
        import torch
        if not torch.cuda.is_available():pytest.skip('CUDA driver unavailable')
    # U0--U1 link, two 80x80m cuboids centered x=100 and x=200,
    # vertical 0..75m; LOS at z=50 intersects both buildings.
    p=np.array([[[0,0,50],[300,0,50],[500,500,50],[600,600,50],
                 [700,700,50],[800,800,50],[900,900,0]]],dtype=np.float32)
    b=np.array([[100,0,40,-40],[200,0,40,-40]],dtype=np.float32)
    bo=np.array([[17,17,120]],dtype=np.int32)
    ref=compute_channel_gain_v67_np(p,b,bo,3,20,50.,obstacle_model='multi_obstacle',
                                    per_building_loss_db=12.,blackout_shape='circle_m')
    actual=_phy_world_on_device(device,p,b,bo)
    expected=G0_1M/300**2*10**(-2*12/10)
    assert math.isclose(float(ref[0,0,1]),expected,rel_tol=2e-5)
    assert math.isclose(float(actual[0,0,1]),expected,rel_tol=2e-4)
    np.testing.assert_allclose(actual[0,0,1],ref[0,0,1],rtol=2e-4,atol=1e-16)
    # Move radio path above the top of 75m building: free-space 1/d² applies.
    high=p.copy();high[0,0,2]=high[0,1,2]=100
    high_expected=G0_1M/300**2
    high_actual=_phy_world_on_device(device,high,b,bo)
    assert math.isclose(float(high_actual[0,0,1]),high_expected,rel_tol=2e-4)
    # A radio endpoint inside blackout is not just attenuated: every link=0.
    black_p=p.copy();black_p[0,1]=[875.,875.,50.]
    blackout_gain=_phy_world_on_device(device,black_p,b,bo)
    assert np.all(blackout_gain[0,1,:]==0.)
    assert np.all(blackout_gain[0,:,1]==0.)
    # Independent geometry check: sensor/physical link at same height intersects.
    assert all(segment_box_hit(p[0,0],p[0,1],bb) for bb in b)
    assert not any(segment_box_hit(high[0,0],high[0,1],bb) for bb in b)


@pytest.mark.parametrize('seed',[44,45])
def test_gpu_real_reset_and_runtime_one_step(seed):
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA driver unavailable')
    w=_make_world('cuda:0',4,seed)
    b,bo,pos,truth=assert_geometry(w)
    ref=compute_channel_gain_v67_np(
        w.buffers['positions'].numpy().astype(np.float32),
        b[0].astype(np.float32),bo[0],3,20,50.,
        obstacle_model='multi_obstacle',per_building_loss_db=12.,blackout_shape='circle_m')
    np.testing.assert_allclose(w.network.data['gain'].numpy()[0],ref[0],rtol=0.003,atol=1e-13)
    x=wp.array(np.zeros((4,6,2),np.float32),dtype=wp.float32,device='cuda:0')
    discrete=wp.array(np.ones((4,6),np.int32),dtype=wp.int32,device='cuda:0')
    w.step(x,discrete)
    assert not w.network.data['overflow'].numpy().any()
    assert not w.buffers['failed'].numpy().any()
    assert np.isfinite(w.buffers['obs'].numpy()).all()
    assert np.isfinite(w.buffers['reward'].numpy()).all()
