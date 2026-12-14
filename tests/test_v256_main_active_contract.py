"""Historical release assets: frozen V254 world and V255 Actor-BN.

This is a CPU, source-only test. It does NOT assert scientific convergence.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENE = "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"
LEGACY = "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_legacy12.yaml"
ACTOR = "uav_network/algorithms/baselines/matd3_actor_hidden_bn.py"
RUN = "scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh"


def test_v256_selected_main_scenario_is_exact_40_target_20_building_preset():
    cfg = yaml.safe_load((ROOT / SCENE).read_text())
    assert cfg["scene_v240"] is True
    assert cfg["num_targets"] == 40
    assert cfg["num_buildings"] == 20
    assert cfg["num_blackouts"] == 7
    assert cfg["num_uavs"] == 6
    assert cfg["safety_horizon_s"] == 1200
    assert cfg["uav_alt_m"] == 100.0
    assert cfg["rect_building_height_m"] == 110.0
    assert cfg["pd"] == .9 and cfg["pf"] == .1
    assert cfg["obs_schema_v2"] is True
    assert cfg["rf_obstacle_model"] == "rooftop_knife_edge"
    assert cfg["enable_tx_power_control"] is False
    assert cfg["tx_power_w"] == .1
    assert cfg["blackout_shape"] == "circle_m"
    assert cfg["obstacle_shape"] == "rectangle"
    assert (ROOT / LEGACY).is_file()


def test_v256_readme_and_doc_index_point_to_real_current_assets():
    # V415 explicitly retired this profile; preserve its archived assertions.
    readme = (ROOT / "docs/archive/README_V267_HISTORICAL_20261214.md").read_text()
    index = (ROOT / "docs/INDEX.md").read_text()
    for name in (SCENE, LEGACY, ACTOR, RUN, "docs/v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md"):
        assert (ROOT / name).is_file(), name
        assert name in readme, name
    assert "40 static targets" in readme
    assert "BatchNorm1d(256)" in readme
    assert "60.34%" in readme and "22.97%" in readme
    assert "V254" in index and "V255" in index
    assert "Current source of truth:** [V179" not in index
    assert "Current working branch: V179" not in readme


def test_v256_main_active_launcher_uses_correct_experiment_without_mutating_vanilla():
    shell = (ROOT / RUN).read_text()
    assert "--matd3-actor-hidden-bn" in shell
    assert "--algorithm matd3" in shell
    assert "--baseline-mode canonical_continuous" in shell
    assert "--replay-action-mode raw" in shell
    assert "--world-device cuda:0 --learner-device cuda:0" in shell
    assert f"--scenario {SCENE}" in shell
    assert "--envs 1024" in shell and "--batch-size 2048" in shell and "--steps 160" in shell
    assert 'for seed in 44 45; do' in shell
    assert "--matd3-actor-bn " not in shell
    source = (ROOT / ACTOR).read_text()
    assert "checkpoint_format = \"v255_matd3_actor_hidden_bn_v1\"" in source
    assert "nn.BatchNorm1d(first.out_features)" in source
    assert "nn.BatchNorm1d(second.out_features)" in source
    assert "CanonicalContinuousMATD3.__init__" in source
    assert (ROOT / "uav_network/algorithms/baselines/canonical_continuous.py").is_file()


def test_v256_ci_checks_active_presets_and_clean_release_branch():
    workflow = (ROOT / ".github/workflows/project-governance.yml").read_text()
    assert '"integration/**"' in workflow
    assert "verify_source_manifests.py --check" in workflow
    # V417 CI collects every remaining test; it no longer names the retired
    # 20-building/40-target/hidden-BN launcher as the active production suite.
    assert "verify_scenario_lock_v417.py --check" in workflow
    assert "run_full_regression_v417.py --output outputs/ci/full_cpu" in workflow
    assert "requirements/cpu.txt" in workflow
    assert "submodules: recursive" in workflow
    assert "--scope changed" in workflow
