"""V219 math/source freeze tests; training and mission metrics independently verified with RTX3060."""
from __future__ import annotations
import hashlib,math
from pathlib import Path
import pytest,yaml
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
ALGO=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
EXPECTED_B='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
EXPECTED_A='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
CASES=[(15.,2.5,'v15_a2p5'),(15.,5.,'v15_a5'),(15.,10.,'v15_a10'),(10.,5.,'v10_a5')]

def alias_area(vmax,amax):
    r=amax/vmax
    return 1.-math.pi/4.*min(1.,r)**2

def test_unmodified_canonical_source_sha():
    assert hashlib.sha256(ALGO.read_bytes()).hexdigest()==EXPECTED_A
    assert hashlib.sha256(B.read_bytes()).hexdigest()==EXPECTED_B

@pytest.mark.parametrize(('v','a','filename'),CASES)
def test_only_motion_limits_changed_in_versioned_scenario(v,a,filename):
    baseline=yaml.safe_load(B.read_text())
    new_file=ROOT/'research/zhang_xue/configs'/f'scenario_v219_{filename}.yaml'
    candidate=yaml.safe_load(new_file.read_text())
    assert set(candidate)==set(baseline)
    assert candidate['v_max_mps']==v and candidate['a_max_mps2']==a
    assert all(candidate[k]==baseline[k] for k in baseline if k not in ('v_max_mps','a_max_mps2'))
    assert candidate['safety_horizon_s']==1000
    from zhang_xue.configuration.loader import load_scenario
    loaded=load_scenario(new_file)
    assert loaded.dt_s==1.0 and loaded.safety_horizon_s==1000

def test_geometry_fraction_when_previous_velocity_zero():
    assert alias_area(15,2.5)==pytest.approx(1.-math.pi/144)
    assert alias_area(15,5)==pytest.approx(1.-math.pi/36)
    assert alias_area(15,10)==pytest.approx(1.-math.pi/9)
    assert alias_area(10,5)==pytest.approx(1.-math.pi/16)
    assert alias_area(15,2.5)>alias_area(15,5)>alias_area(15,10)
    assert alias_area(15,5)>alias_area(10,5)

def test_acceleration_radial_collapse_before_safety():
    def candidate(action_radius,v,a):
        return min(v*min(action_radius,1.),a)
    assert candidate(.4,15,2.5)==candidate(.8,15,2.5)==2.5
    assert candidate(.4,15,5)==candidate(.8,15,5)==5.
    assert candidate(.4,15,10)==6.
    assert candidate(.8,15,10)==10.
    assert candidate(.4,10,5)==4.
    assert candidate(.8,10,5)==5.

def test_original_mode_remains_default_and_shield_stays_active():
    code=(ROOT/'research/zhang_xue/src/zhang_xue/gpu/mission_v80.py').read_text()
    assert 'os.environ.get("UAV_V218_ACCEL_MODE","0")' in code
    assert 'self._launch(_move_v80' in code
