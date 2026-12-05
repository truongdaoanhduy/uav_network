import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.experiments import v249_horizon_benchmark as bench
from scripts.experiments import v251_compare_rf as paired


def test_unchanged_pair_profiles_validate_under_optimized_python():
    result = subprocess.run(
        [sys.executable, "-O", "-c", "from scripts.experiments.v251_compare_rf import validate_profiles; validate_profiles()"],
        cwd=Path(__file__).resolve().parents[1], env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def _metric_fixture(*args):
    return {"map_fingerprints": {"truth": "test fixture"},
            "snapshots": {"1200": {"gcs_data_packet_pdr_invalid": [False]}}}


def _paired_args(monkeypatch, tmp_path):
    monkeypatch.setattr(paired.wp, "init", lambda: None)
    monkeypatch.setattr(sys, "argv", ["test", "--device", "cpu", "--envs", "1", "--output-dir", str(tmp_path)])


def test_verified_pair_is_immutable_on_rerun(monkeypatch, tmp_path):
    _paired_args(monkeypatch, tmp_path)
    monkeypatch.setattr(paired, "run", _metric_fixture)
    paired.main()
    pair = next(tmp_path.glob("paired-*.json"))
    original = pair.read_bytes()
    profile = next(tmp_path.glob("*rooftop.json"))
    original_profile = profile.read_bytes()

    def later_bad_profile(*args):
        raise AssertionError("rerun was allowed to begin despite existing immutable outputs")

    monkeypatch.setattr(paired, "run", later_bad_profile)
    with pytest.raises(FileExistsError, match="fresh"):
        paired.main()
    assert pair.read_bytes() == original
    assert profile.read_bytes() == original_profile


def test_failed_fresh_pair_does_not_publish_verified_artifact(monkeypatch, tmp_path):
    _paired_args(monkeypatch, tmp_path)

    def bad_roof(cfg, *args):
        result = _metric_fixture()
        if "rooftop" in cfg.name:
            result["snapshots"]["1200"]["gcs_data_packet_pdr_invalid"] = [True]
        return result

    monkeypatch.setattr(paired, "run", bad_roof)
    with pytest.raises(RuntimeError, match="invalid PDR cohort"):
        paired.main()
    assert not list(tmp_path.glob("paired-*.json"))
    assert json.loads(next(tmp_path.glob("*rooftop.json")).read_text())["snapshots"]["1200"]["gcs_data_packet_pdr_invalid"] == [True]
    assert not list(tmp_path.glob("*.tmp"))


def _put(buf, key, index, value, device):
    a = buf[key]
    host = a.numpy().copy()
    host[index] = value
    bench.wp.copy(a, bench.wp.array(host, dtype=a.dtype, device=device))


def test_rejected_reset_is_not_a_flight_tick(monkeypatch):
    make_world = bench.WarpParallelMissionV80

    def rejected_after_reset(params):
        world = make_world(params)
        for key, value in (("done", 1), ("failed", 1), ("terminated", 1), ("termination_reason", 1), ("safety_reason", 64)):
            _put(world.buffers, key, 0, value, params.device)
        return world

    monkeypatch.setattr(bench, "WarpParallelMissionV80", rejected_after_reset)
    with pytest.raises(RuntimeError, match=r"reset rejected.*worlds.*64"):
        bench.run(paired.PROFILES["legacy12"], "cpu", 11012, 1, "hover", "native", 1)


def test_true_location_sampled_with_negative_evidence_is_not_positive_detection(monkeypatch):
    make_world = bench.WarpParallelMissionV80

    def negative_sensor_sample(params):
        world = make_world(params)
        target = int(np.flatnonzero(world.buffers["truth"].numpy()[0])[0])
        n = world.network.data
        _put(n, "ledger_gen", (0, 0, 0, target), 0, params.device)
        _put(n, "ledger_neg", (0, 0, 0, target), 3, params.device)
        return world

    monkeypatch.setattr(bench, "WarpParallelMissionV80", negative_sensor_sample)
    snapshot = bench.run(paired.PROFILES["legacy12"], "cpu", 11012, 1, "hover", "native", 1)["snapshots"]["1"]
    assert snapshot["local_true_observed"] == snapshot["local_true_locations_sampled"] == [1]
    assert snapshot["local_true_locations_with_positive_evidence_at_snapshot"] == [0]


def test_publish_json_is_atomic_and_create_only(tmp_path):
    path = tmp_path / "verified.json"
    with pytest.raises(ValueError):
        paired.publish_json(path, {"bad": float("nan")})
    assert not list(tmp_path.iterdir())

    paired.publish_json(path, {"attempt": 1})
    with pytest.raises(FileExistsError):
        paired.publish_json(path, {"attempt": 2})
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == {"attempt": 1}


def test_active_reservation_prevents_overlapping_attempts(tmp_path):
    output = tmp_path / "paired.json"
    with paired.reserve_artifact_paths(output, []):
        with pytest.raises(FileExistsError, match="fresh"):
            with paired.reserve_artifact_paths(output, []):
                pytest.fail("concurrent reservation succeeded")
    assert not list(tmp_path.iterdir())


def test_positive_true_cell_counts_once_and_uses_unsigned_evidence(monkeypatch):
    make_world = bench.WarpParallelMissionV80

    def sampled_targets(params):
        world = make_world(params)
        target = int(np.flatnonzero(world.buffers["truth"].numpy()[0])[0])
        for u in (0, 1):
            n = world.network.data
            _put(n, "ledger_gen", (0, u, u, target), 0, params.device)
            _put(n, "ledger_pos", (0, u, u, target), 65535, params.device)
        return world

    monkeypatch.setattr(bench, "WarpParallelMissionV80", sampled_targets)
    s = bench.run(paired.PROFILES["legacy12"], "cpu", 11012, 1, "hover", "native", 1)["snapshots"]["1"]
    assert s["local_true_locations_sampled"] == s["local_true_locations_with_positive_evidence_at_snapshot"] == [1]


def test_paired_wrapper_can_supply_named_presets_and_horizon(monkeypatch, tmp_path):
    import yaml

    _paired_args(monkeypatch, tmp_path)
    profiles = {}
    for name, old in reversed(tuple(paired.PROFILES.items())):
        path = tmp_path / f"fixture-{name}.yaml"
        cfg = yaml.safe_load(old.read_text())
        cfg["safety_horizon_s"] = 42
        path.write_text(yaml.safe_dump(cfg))
        profiles[name] = path

    calls = []

    def runner(cfg, *args):
        calls.append((cfg.name, args[-1]))
        result = _metric_fixture()
        result["snapshots"]["42"] = result["snapshots"].pop("1200")
        return result

    monkeypatch.setattr(paired, "run", runner)
    paired.main(profiles, (100, 110, .90, .10, 42))
    assert calls == [("fixture-legacy12.yaml", 42), ("fixture-rooftop.yaml", 42)]
    assert len(list(tmp_path.glob("paired-*.json"))) == 1


def test_unfunded_uav_adds_no_live_time_when_retired_before_physics(monkeypatch):
    from scripts.experiments.v252_compare_rf import PROFILES
    make_world = bench.WarpParallelMissionV80

    def one_near_empty_uav(params):
        world = make_world(params)
        _put(world.buffers, "battery", (0, 0), 10.0, params.device)
        # Reflect the same battery-positive value in the observation.
        _put(world.buffers, "obs", (0, 0, 4), 10.0 / params.e_max_j, params.device)
        return world

    monkeypatch.setattr(bench, "WarpParallelMissionV80", one_near_empty_uav)
    out = bench.run(PROFILES["legacy12"], "cpu", 11012, 1, "hover", "native", 1)["snapshots"]["1"]
    assert out["battery_dead_count"] == [1]
    assert out["live_uav_seconds"] == [5.0]
