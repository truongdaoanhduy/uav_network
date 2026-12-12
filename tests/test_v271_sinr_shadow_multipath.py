"""V271 experimental stochastic PHY model invariants, no modifications to production."""
import numpy as np
import pytest
from scripts.audits.v271_sinr_shadow_multipath_gpu import (
    RADIOS, attach_shadow_multipath_world, rician_power, symmetric_normals,
)
from scripts.audits.v271_sinr_link_snapshot import stress_two_tx


def test_multipath_unit_mean_and_nonnegative():
    rng=np.random.default_rng(1)
    x=rng.standard_normal(300000);q=rng.standard_normal(300000)
    for k in (0.0,10.0):
        p=rician_power(x,q,k)
        assert np.all(p>=0)
        assert abs(float(np.mean(p))-1.0)<0.01


def test_random_link_factors_symmetric_reproducible_and_unique():
    a=symmetric_normals(np.random.default_rng(44),256)
    b=symmetric_normals(np.random.default_rng(44),256)
    assert a.shape==(256,RADIOS,RADIOS)
    assert np.array_equal(a,b)
    assert np.array_equal(a,a.transpose(0,2,1))
    assert np.count_nonzero(np.diagonal(a,axis1=1,axis2=2))==0
    assert not np.array_equal(a[:,0,1],a[:,1,2])


def test_cochannel_interference_never_improves_snapshot_sinr():
    rng=np.random.default_rng(44)
    gains=rng.random((123,7,7))*1e-11
    out=stress_two_tx(gains,0.1,4.38957709293155e-13)
    for v in out.values():
        assert v['with_one_concurrent_interferer_6db_pct']<=v['solo_6db_pct']
        assert v['with_one_concurrent_interferer_given_signal_pct']<=100


def test_snapshot_zero_gain_and_scene_invariant_cpu():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from pathlib import Path
    p=GPUWorldV80Params.from_yaml('research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml',envs=2,seed=44,device='cpu')
    a=WarpParallelMissionV80(p)
    b=attach_shadow_multipath_world('full',44)(p)
    for key in ('positions','truth'):
        assert np.array_equal(a.buffers[key].numpy(),b.buffers[key].numpy())
    ga=a.network.data['gain'].numpy();gb=b.network.data['gain'].numpy()
    assert np.array_equal(ga==0,gb==0)
    assert np.array_equal(gb,gb.transpose(0,2,1))
    assert np.all(np.isfinite(gb)) and np.all(gb>=0)
    assert np.any(np.abs((gb[ga>0]/ga[ga>0])-1)>0.01)
