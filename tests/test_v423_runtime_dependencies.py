"""Reused norm and validation sources belong to the V423 startup contract."""
import json
import shutil
from pathlib import Path
import pytest


@pytest.mark.parametrize("dependency", [
    "baselines_clean/hidden_norm_v421.py",
    "baselines_clean/matd3_hidden_norm_v421.py",
    "scripts/presets/selected_v421.py",
])
def test_runtime_guard_rejects_mutated_reused_dependency(monkeypatch, tmp_path, dependency):
    from scripts.maintenance import verify_scenario_lock_v423 as guard
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / guard.LOCK).read_text())
    for name in {guard.LOCK, guard.PARENT, *data["files"], dependency}:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    monkeypatch.setattr(guard, "check_v422", lambda root: [])
    assert guard.check(tmp_path) == []
    target = tmp_path / dependency
    target.write_text(target.read_text() + "\n# changed dependency\n")
    assert any(dependency in error for error in guard.check(tmp_path))
