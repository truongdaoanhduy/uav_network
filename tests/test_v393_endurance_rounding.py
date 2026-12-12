"""V393 reference energy benchmark must separate physical flight from FP32 residual."""
import pytest
from scripts.gpu.moving_network_endurance_v372 import orbit_until_empty_v372


def test_real_endurance_ledger_exposes_physical_propulsion_and_rounding():
    r=orbit_until_empty_v372(power_w=.1,frame_bytes=90,step_limit=8,
                              extended_horizon=20,seed=44)
    components=r['energy_components_j']
    assert 'battery_rounding_j' in components
    assert components['flight_propulsion_plus_avionics']>=0
    assert sum(components.values())==pytest.approx(r['energy_total_battery_drain_j'],abs=.01)
