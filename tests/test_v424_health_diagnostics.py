"""Health measurements use real exposure and cannot alter actor BN or RNG."""
import copy
import json
import pytest
import torch
from tests.test_v424_radial_actor import model


@pytest.mark.parametrize("algo, projected", [("matd3", 1.), ("masac", 1.)])
def test_health_probe_preserves_training_state_and_uses_alive_exposure(algo, projected):
    from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424
    m = model("legacy_projected", algo=algo)
    with torch.no_grad():
        head = m.actor.mlp.net[-1]
        head.weight.zero_()
        head.bias.fill_(1.)
    obs = torch.zeros(2,2,12)
    obs[...,9] = torch.tensor([[1.,0.],[1.,1.]])
    health = HealthDiagnosticsV424("cpu")
    health.observe(m.adapter.get_alive_mask(obs), dict(
        oob_events=torch.tensor([1.,0.]),
        obstacle_collision_events=torch.tensor([0.,1.]),
        uav_uav_collision_events=torch.tensor([2.,0.])))
    before = copy.deepcopy(m.state_dict())
    rng = torch.get_rng_state().clone()
    flags = [n.training for n in m.modules()]
    result = health.snapshot(m, obs)
    assert result["alive_uav_steps"] == 3.
    assert result["oob_per_100_alive_steps"] == pytest.approx(100/3)
    assert result["collision_per_100_alive_steps"] == 100.
    assert result["policy_probe_xy_projection_rate"] == projected
    assert result["bn_running_stats_rms_drift"] == 0.
    assert flags == [n.training for n in m.modules()]
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in m.state_dict().items():
        assert torch.equal(before[key], value), key
    assert health.snapshot(m, obs)["alive_uav_steps"] == 0.


def test_v424_training_persists_health_metrics_in_canonical_log(tmp_path):
    from scripts.presets.selected_v424 import main
    main(["train", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
          "--outer-steps", "8", "--checkpoint-dir", str(tmp_path/"train")])
    rows=[json.loads(line) for line in (tmp_path/"train/training_diagnostics.jsonl").read_text().splitlines()]
    assert len(rows)==2
    for row in rows:
        point=row["point"]
        assert point["Training/alive_uav_steps"]==48.
        assert 0.<=point["Training/policy_probe_xy_projection_rate"]<=1.
        assert point["Training/bn_running_stats_rms_drift"]>=0.
        assert point["Training/oob_per_100_alive_steps"]>=0.
