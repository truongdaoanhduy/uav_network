import pytest
import torch

from scripts.experiments.v249_horizon_benchmark import (
    MOTION_FLAG_DEFAULTS,
    benchmark_motion_flags,
    common_deadline_confirmation_auc,
    exposure_fraction,
    legal_cell_aoi_s,
    pre_tick_live_exposure,
    safe_mission_success,
)


def test_live_exposure_excludes_dead_slots_and_completed_worlds():
    obs = torch.zeros((3, 6, 11))
    obs[:, :2, 4] = 1
    obs[:, 0, 5] = 1
    obs[:, 1, 10] = 1
    active = torch.tensor([True, False, True])
    obs[2, :, 4] = 0
    exposure, radio, route = pre_tick_live_exposure(obs, active, dt_s=1).T
    assert exposure.tolist() == [2, 0, 0]
    assert exposure_fraction(radio, exposure) == [0.5, None, None]
    assert exposure_fraction(route, exposure) == [0.5, None, None]
    obs[0, 1, 4] = 0
    exposure2, radio2, route2 = pre_tick_live_exposure(obs, active, dt_s=1).T
    assert exposure_fraction(radio + radio2, exposure + exposure2) == [1 / 3, None, None]
    assert exposure_fraction(route + route2, exposure + exposure2) == [2 / 3, None, None]


def test_safe_success_is_not_factual_full_confirmation_or_reason_equality():
    assert safe_mission_success(torch.tensor([0, 1, 2, 4, 5, 6, 7, 8, 16, 20])).tolist() == [
        False, False, False, True, False, True, False, False, False, False]


def test_deadline_auc_holds_observed_state_and_aoi_ages_frozen_generation():
    assert common_deadline_confirmation_auc(
        torch.tensor([1.5, 2.0]), torch.tensor([2, 4]), torch.tensor([1.0, 0.5]), 4
    ).tolist() == [0.875, 0.5]
    generation = torch.tensor([[1, -1, 2]])
    legal = torch.tensor([[True, True, False]])
    assert legal_cell_aoi_s(generation, legal, torch.tensor([2]), 1).tolist() == [1.5]
    assert legal_cell_aoi_s(generation, legal, torch.tensor([4]), 1).tolist() == [3.5]


def test_motion_ablation_environment_is_not_silent(monkeypatch):
    for name in MOTION_FLAG_DEFAULTS:
        monkeypatch.delenv(name, raising=False)
    assert benchmark_motion_flags() == MOTION_FLAG_DEFAULTS
    monkeypatch.setenv("UAV_V218_ACCEL_MODE", "1")
    with pytest.raises(ValueError, match="UAV_V218_ACCEL_MODE"):
        benchmark_motion_flags()
