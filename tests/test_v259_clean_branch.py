"""V259 clean tree contracts: readable HEAD without rewriting research branches."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCENE = "research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml"
ACTOR = "uav_network/algorithms/baselines/matd3_actor_hidden_bn.py"
RUNNER = "scripts/gpu/run_v81_real_rollout.py"
LAUNCH = "scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh"
KEEP_GPU = {"run_v81_real_rollout", "episode_metrics_v87", "p02_run_state",
            "replay_v84", "rollout_v82_contracts", "v138_forensic_journal",
            "v178_ds_monitor", "v196_cuda_compact_replay",
            "v201_compact_replay_state"}


def files():
    result = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return set(result.decode().split("\0")) - {""}


def test_v259_only_curated_scientific_tree_in_branch():
    tracked = files()
    assert len(tracked) <= 320, f"unexpected growth: {len(tracked)}"
    assert {SCENE, ACTOR, RUNNER, LAUNCH, "docs/ARCHIVE.md"} <= tracked
    assert not any(p.startswith(("audits/", "reports/", "legacy_evidence/",
                                 "notebooks/", "kaggle_notebooks/", "docs/archive/"))
                   for p in tracked)
    banned = {".jsonl", ".log", ".png", ".svg", ".jpg", ".zip", ".csv", ".pt"}
    assert not any(Path(p).suffix.lower() in banned for p in tracked)
    assert sorted(Path(p).name for p in tracked if "/" not in p).count("README.md") == 1
    assert "docs/v254_40_targets/README_VI.md" in tracked
    assert "docs/v255_matd3_actor_hidden_bn/README_VI.md" in tracked


def test_v259_active_gpu_dependencies_retained_without_old_launchers():
    kept = {Path(p).stem for p in files() if p.startswith("scripts/gpu/")}
    assert KEEP_GPU <= kept
    assert len(kept) <= 12, kept
    script = (ROOT / LAUNCH).read_text()
    assert "--algorithm matd3 --matd3-actor-hidden-bn" in script
    assert "--envs 512" in script
    assert f"--scenario {SCENE}" in script


def test_v259_simple_branch_setup_and_ci():
    setup = (ROOT / "setup.sh").read_text()
    assert "requirements.txt" in setup
    assert "requirements/cpu.txt" in setup
    assert sorted(p.name for p in ROOT.glob("requirements*.txt")) == ["requirements.txt"]
    assert sorted(p.name for p in (ROOT / "requirements").glob("*.txt")) == ["cpu.txt", "extras.txt"]
    assert "pip install -e" not in setup
    assert "--check-only" in setup
    workflow = (ROOT / ".github/workflows/project-governance.yml").read_text()
    assert '"cleanup/**"' in workflow
    assert "tests/test_v259_clean_branch.py" in workflow
    assert "verify_source_manifests.py --check" in workflow


def test_v259_readme_and_index_local_links_are_real():
    for file in (ROOT / "README.md", ROOT / "docs/INDEX.md", ROOT / "docs/ARCHIVE.md"):
        s = file.read_text()
        links = re.findall(r"\]\(([^)]+)\)", s)
        for link in links:
            name = link.split("#", 1)[0]
            if not name or name.startswith(("https://", "http://")):
                continue
            assert (file.parent / name).exists(), f"broken {file}:{link}"
    assert "40 static targets" in (ROOT / "README.md").read_text()
    assert "BatchNorm1d(256)" in (ROOT / "README.md").read_text()
