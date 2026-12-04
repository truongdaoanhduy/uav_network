"""Opt-in CPU counterpart to the v80 optimistic next-endpoint detector."""
import numpy as np
import pytest
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.mobility.flight_safety_energy import trajectory_safety_violations

CFG = "research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml"

def _detect(gap, velocity, alive=(True,False), **kwargs):
    return trajectory_safety_violations(
        [[200.,200.], [200.+gap,200.]], [[velocity,0.],[75.,0.]],
        alive, [], map_size_m=1000., dt_s=1., uav_safe_distance_m=50., **kwargs,
    )

def test_default_keeps_existing_physical_only_shape():
    assert _detect(63., 10.) == dict(boundary=[], building=[], pairwise=[])

@pytest.mark.parametrize("gap,velocity,expected",[
    (63.,10.,[(0,1)]), # 63 - 20 + 5 = 48: dead UAV contributes zero
    (65.,10.,[]),     # 65 - 20 + 5 = 50: inclusive boundary
    (64.9995,10.,[]), # 0.001 m tolerance matching GPU
    (63.,-10.,[]),    # actually separating
])
def test_next_endpoint_bound_stationary_depleted_node(gap,velocity,expected):
    result = _detect(gap,velocity,next_step_accel_mps2=5.)
    assert not result['pairwise']
    assert result["next_step_pairwise"] == expected

def test_current_collision_takes_precedence():
    result = _detect(55.,10.,next_step_accel_mps2=5.)
    assert result['pairwise'] == [(0,1)]
    assert result['next_step_pairwise'] == []

@pytest.mark.parametrize("enabled",[False,True])
def test_environment_opt_in_fail_closed(monkeypatch,enabled):
    import zhang_xue.environment.transition as transition

    cfg = load_scenario(CFG, overrides=(
        f"enforce_next_step_viability={'true' if enabled else 'false'}",
        "battery_termination_mode=all_depleted",
    ))
    env = ZhangXue7NodePacketEnv(cfg)
    env.reset(seed=44)
    env.positions[:6,:2] = [[200,200],[263,200],[400,400],[500,500],[600,600],[700,700]]
    env.velocities.fill(0)
    env.battery_j[1] = 0
    env.buildings = []
    env.net.update_positions(env.positions, env.velocities)
    before = env.positions.copy()
    planned = np.zeros((6,2)); planned[0,0] = 10.
    # Inject the post-shield fallback so recovery logic cannot hide the detector.
    monkeypatch.setattr(transition,"kinematic_safety_shield",lambda *a: (planned,np.zeros(6)))
    _,_,_,_,terminated,_,info = env.step(np.zeros((6,2)), np.zeros(6,dtype=np.int32))
    assert terminated is enabled
    if enabled:
        assert info["safety_violations"]["next_step_pairwise"] == [(0,1)]
        assert info["termination_reason"] & 1
        assert info["unsafe_sensing_uavs"] == list(range(6))
        np.testing.assert_array_equal(env.positions,before)
    else:
        assert "next_step_pairwise" not in info["safety_violations"]
        assert env.positions[0,0] == before[0,0] + 10.
