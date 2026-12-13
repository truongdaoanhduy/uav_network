"""D1-11: validation is centralized before radio power mutation; no second 3RF check."""
from pathlib import Path
SRC=Path(__file__).resolve().parents[1]/"scripts/gpu"

def test_xy_dest_validation_only_in_shared_guard():
    w=(SRC/"one_hop_world_v365.py").read_text()
    shared=w.index("invalid_actor=validate_actor_action_v405(self,xy,dest,strict)")
    start=w.index("if self._learned_ack_power_v392:",shared)
    stop=w.index("for name, power",start)
    pre=w[start:stop]
    assert shared < start
    assert "getattr(xy,'shape'" not in pre
    assert "getattr(dest,'shape'" not in pre
    assert "RF action device mismatch" not in pre
    assert "xy_t=wp.to_torch(xy)" not in pre
    assert "dest_t=wp.to_torch(dest)" not in pre

def test_shared_actor_guard_has_no_unused_device_import():
    code=(SRC/"neighbor82_rf_guard_v399.py").read_text()
    pre=code[:code.index("def validate_two_rf")]
    assert "from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395" not in pre
