"""V218 CPU mathematical / source protection tests. CUDA truth is scripts/gpu/v218_physics_gate.py."""
import hashlib
from pathlib import Path
import numpy as np
import pytest
from zhang_xue.gpu.v215_disk_math import square_to_disk
ROOT=Path(__file__).resolve().parents[1]
BASE="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
SCENE="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"

def decode_accel(x,prev,mode):
    assert mode in (1,2)
    disk_mode={1:1,2:3}[mode]
    x=np.asarray(x,dtype=np.float64)
    v=np.asarray(prev,dtype=np.float64)+5.0*square_to_disk(x,disk_mode)
    r=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*np.minimum(1.,15./np.maximum(r,1e-12))

def decode_legacy(x,prev):
    target=15.0*square_to_disk(np.asarray(x),0)
    dv=target-np.asarray(prev)
    dv_norm=np.linalg.norm(dv,axis=-1,keepdims=True)
    dv=dv*np.minimum(1.,5./np.maximum(dv_norm,1e-12))
    cmd=prev+dv
    speed=np.linalg.norm(cmd,axis=-1,keepdims=True)
    return cmd*np.minimum(1.,15./np.maximum(speed,1e-12))

def test_unmodified_vanilla_algorithms_and_scenario_sha():
    assert hashlib.sha256((ROOT/"uav_network/algorithms/baselines/canonical_continuous.py").read_bytes()).hexdigest()==BASE
    assert hashlib.sha256((ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml").read_bytes()).hexdigest()==SCENE

@pytest.mark.parametrize("mode", [1,2])
def test_acceleration_semantics_separate_original_action_alias(mode):
    p=np.array([[.25,.25],[.5,.5]],dtype=np.float64)
    zero=np.zeros_like(p)
    old=decode_legacy(p,zero)
    assert np.linalg.norm(old[1]-old[0])<1e-10
    new=decode_accel(p,zero,mode)
    assert np.linalg.norm(new[1]-new[0])>1.2

@pytest.mark.parametrize("mode", [1,2])
@pytest.mark.parametrize("initial_velocity", [[0.,0.],[10.,0.],[15.,0.],[-15.,0.],[14.,-3.]])
def test_speed_and_delta_accel_physical_feasible(mode,initial_velocity):
    rng=np.random.default_rng(44)
    actions=rng.uniform(-1,1,(2000,2))
    vprev=np.broadcast_to(initial_velocity,actions.shape)
    output=decode_accel(actions,vprev,mode)
    assert np.max(np.linalg.norm(output,axis=-1))<=15+1e-9
    assert np.max(np.linalg.norm(output-vprev,axis=-1))<=5+1e-9

@pytest.mark.parametrize("mode",[1,2])
def test_cpu_controlled_accel_at_zero_velocity(mode):
    actions=np.array([[0,0],[0.25,0.25],[0.5,0.5]],dtype=np.float64)
    out=decode_accel(actions,np.zeros_like(actions),mode)
    np.testing.assert_allclose(out[0],0,atol=1e-12)
    assert np.linalg.norm(out[2])>np.linalg.norm(out[1])>0

def test_legacy_default_launcher_and_safety_shield_not_bypassed():
    source=(ROOT/"research/zhang_xue/src/zhang_xue/gpu/mission_v80.py").read_text()
    k=(ROOT/"research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py").read_text()
    assert 'os.environ.get("UAV_V218_ACCEL_MODE","0")' in source
    assert '"0","1","2"' in source
    assert 'self._launch(_move_v80' in source
    assert "if accel_mode == 0:" in k
    assert "_clamp_vel_v80(vel[e, u, 0], vel[e, u, 1], cx, cy, dt_s, v_max, a_max)" in k
    assert "v_nom = wp.vec2(vx,vy)" in k
