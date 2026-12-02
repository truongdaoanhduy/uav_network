"""V215 TEST CONTRACT: source baseline unchanged, GPU motion mapping != decoder mapping."""
import hashlib
from pathlib import Path
import numpy as np
import pytest

from zhang_xue.gpu.v215_disk_math import square_to_disk,inverse_elliptical,disk_excess
from zhang_xue.learners.actor_adapter import scale_normalized_xy_to_mps

ROOT=Path(__file__).resolve().parents[1]
BASE="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
SCENE="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"

def test_sha_algorithm_and_scenario():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py")==BASE
    assert sha(ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml")==SCENE

@pytest.mark.parametrize("mode",[0,1,2,3])
def test_disk_domain_and_cpu_decoder(mode):
    x=np.random.default_rng(44).uniform(-1,1,size=(10000,2))
    y=square_to_disk(x,mode)
    assert np.max(np.linalg.norm(y,axis=-1))<1+1e-10
    z=scale_normalized_xy_to_mps(x,v_max_mps=15,disk_mode=mode)
    np.testing.assert_allclose(z,y*15,rtol=1e-13,atol=1e-13)

def test_elliptical_bijection():
    x=np.random.default_rng(4).uniform(-1,1,size=(10000,2))
    out=square_to_disk(x,1)
    inverse=inverse_elliptical(out)
    np.testing.assert_allclose(x,inverse,atol=2e-6)

@pytest.mark.parametrize("mode",[1,2,3])
def test_split_original_alias_pair_only_decoder(mode):
    pair=np.array([[.8,.8],[1.,1.]])
    y=square_to_disk(pair,mode)
    assert np.linalg.norm(y[1]-y[0])>0.06

def test_original_alias_pair():
    pair=np.array([[.8,.8],[1.,1.]])
    z=square_to_disk(pair,0)
    np.testing.assert_allclose(z[0],z[1],atol=1e-15)

def test_radial_penalty_l2_sq_and_zero():
    p=np.array([[[.8,.8]],[[1.,1.]],[[.2,.2]]])
    l2=disk_excess(p,.1)
    sq=disk_excess(p,.1,True)
    assert l2[1]>l2[0]>l2[2]==0
    assert sq[1]>sq[0]>sq[2]==0
    np.testing.assert_allclose(l2[0],.1*(np.sqrt(1.28)-1),rtol=1e-6)

def test_shirley_uniform_disk_second_moment():
    x=np.random.default_rng(10).uniform(-1,1,size=(100000,2))
    y=square_to_disk(x,3)
    assert abs(np.mean(np.sum(y*y,axis=-1))-.5)<.005

def test_legacy_cpu_velocity_reference():
    xy=np.array([[.8,.8],[1.,1.],[.2,.3]])
    canonical=xy/np.maximum(np.linalg.norm(xy,axis=1,keepdims=True),1)
    np.testing.assert_allclose(scale_normalized_xy_to_mps(xy,v_max_mps=15),
                               canonical*15,atol=1e-12)

def test_invalid_configs_rejected():
    for m in (-1,4,"1",None):
        with pytest.raises(ValueError): square_to_disk(np.zeros((3,2)),m)
    with pytest.raises(ValueError):disk_excess(np.zeros((2,2)),weight=-1)
