"""V257 lean dependency profiles preserve GPU, CPU and legacy Kaggle contracts."""
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]


def active(name: str, seen: frozenset[str] = frozenset()) -> set[str]:
    assert name not in seen, f"cyclic requirement include: {name}"
    result = set()
    for raw in (ROOT / name).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            result.update(active(line[3:].strip(), seen | {name}))
        else:
            result.add(line)
    return result


def pins(name: str) -> dict[str, str]:
    result = {}
    for line in active(name):
        if line.startswith(("-", "warp-lang @")):
            continue
        req = Requirement(line)
        key = canonicalize_name(req.name)
        assert key not in result, key
        result[key] = str(req.specifier)
    return result


def test_v257_legacy_all_in_one_resolves_to_gpu_plus_tracking():
    root = ROOT / "requirements.txt"
    assert [x for x in root.read_text().splitlines() if x and not x.startswith("#")] == [
        "-r requirements-vast.txt", "-r requirements-tracking.txt"]
    assert active("requirements.txt") == active("requirements-vast.txt") | active("requirements-tracking.txt")


def test_v257_cpu_and_gpu_have_identical_scientific_pins_except_torch():
    gpu, cpu = pins("requirements-vast.txt"), pins("requirements-sandbox.txt")
    assert gpu.keys() == cpu.keys()
    assert gpu["torch"] == "==2.7.1+cu118" and cpu["torch"] == "==2.7.1+cpu"
    for name in gpu.keys() - {"torch"}:
        assert gpu[name] == cpu[name]
    for name, index in [("requirements-vast.txt", "cu118"), ("requirements-sandbox.txt", "cpu")]:
        lines = active(name)
        assert f"--extra-index-url https://download.pytorch.org/whl/{index}" in lines
        assert any(x.startswith("warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/") for x in lines)
        assert "-e ." in lines and "-e ./research/zhang_xue" in lines


def test_v257_tracking_and_plots_remain_optional():
    core, optional = pins("requirements-vast.txt"), pins("requirements-tracking.txt")
    assert not (core.keys() & optional.keys())
    assert optional == {
        "wandb": "==0.31.2",
        "wandb-workspaces": "==0.4.13",
        "nbformat": "==5.10.4",
        "huggingface-hub": "==1.33.0",
        "matplotlib": "==3.10.9",
    }
    assert pins("requirements-plots.txt") == {"matplotlib": "==3.10.9"}


def test_v257_legacy_kaggle_gate_sees_every_expected_pin():
    from scripts.gpu.v226_dependency_gate import PROJECT_PINS
    combined = pins("requirements.txt")
    for distribution, version in PROJECT_PINS.items():
        if canonicalize_name(distribution) == "warp-lang":
            assert any("warp_lang-1.18.0%2Bcu12" in line for line in active("requirements.txt"))
        else:
            assert combined[canonicalize_name(distribution)] == f"=={version}"
