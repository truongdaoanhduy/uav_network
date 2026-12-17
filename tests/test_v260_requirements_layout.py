"""Clean-branch dependencies: one root runtime, CPU/extras profiles and an opt-in full-test profile."""
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
GPU = "requirements.txt"
CPU = "requirements/cpu.txt"
EXTRAS = "requirements/extras.txt"


def lines(path: str) -> list[str]:
    return [s.strip() for s in (ROOT / path).read_text().splitlines()
            if s.strip() and not s.lstrip().startswith("#")]


def pins(path: str) -> dict[str, str]:
    found = {}
    for line in lines(path):
        if line.startswith(("-", "warp-lang @")):
            continue
        req = Requirement(line)
        key = canonicalize_name(req.name)
        assert key not in found, f"duplicate pin {key}: {path}"
        found[key] = str(req.specifier)
    return found


def test_v260_one_requirements_at_root_two_profiles_in_subfolder():
    assert [p.name for p in ROOT.glob("requirements*.txt")] == ["requirements.txt"]
    assert sorted(p.name for p in (ROOT / "requirements").glob("*.txt")) == [
        "cpu.txt", "extras.txt", "test_full.txt"
    ]
    # Historical node name retained; full-test dependencies stay opt-in.
    assert all(not s.startswith("-r ") for path in (GPU, CPU, EXTRAS)
               for s in lines(path))
    for obsolete in ("requirements-vast.txt", "requirements-sandbox.txt",
                     "requirements-tracking.txt", "requirements-plots.txt"):
        assert not (ROOT / obsolete).exists()


def test_v260_cpu_gpu_scientific_pins_match_except_torch():
    gpu, cpu = pins(GPU), pins(CPU)
    assert gpu.keys() == cpu.keys()
    assert gpu["torch"] == "==2.7.1+cu118"
    assert cpu["torch"] == "==2.7.1+cpu"
    for key in gpu.keys() - {"torch"}:
        assert gpu[key] == cpu[key]
    for name, index in ((GPU, "cu118"), (CPU, "cpu")):
        contents = lines(name)
        assert f"--extra-index-url https://download.pytorch.org/whl/{index}" in contents
        assert any(s.startswith("warp-lang @ https://github.com/NVIDIA/warp/releases/"
                                "download/v1.20.1/") for s in contents)
        assert "-e ." in contents and "-e ./research/zhang_xue" in contents


def test_v260_optional_packages_are_not_default_runtime():
    assert not (pins(GPU).keys() & pins(EXTRAS).keys())
    assert pins(EXTRAS) == {
        "wandb": "==0.31.2",
        "wandb-workspaces": "==0.4.13",
        "nbformat": "==5.10.4",
        "huggingface-hub": "==1.33.0",
        "matplotlib": "==3.10.9",
        "pyarrow": "==21.0.0",
        "zstandard": "==0.25.0",
    }
    assert "wandb" not in pins(GPU)
    assert "matplotlib" not in pins(CPU)


def test_v260_historical_kaggle_gate_pins_remain_available_by_opt_in():
    from scripts.gpu.v226_dependency_gate import PROJECT_PINS

    combined = pins(GPU) | pins(EXTRAS)
    for package, expected in PROJECT_PINS.items():
        if canonicalize_name(package) == "warp-lang":
            assert expected == "1.18.0+cu12"  # Archived V226 gate retains its original contract.
            assert any("warp_lang-1.20.1%2Bcu12" in s for s in lines(GPU))
        else:
            assert combined[canonicalize_name(package)] == f"=={expected}"


def test_v260_setup_docs_and_ci_reference_actual_files():
    paths = (GPU, CPU, EXTRAS)
    for p in paths:
        assert (ROOT / p).is_file(), p
    for path in ("README.md", "docs/INSTALL.md"):
        content = (ROOT / path).read_text()
        assert all(x in content for x in paths)
    assert CPU in (ROOT / ".github/workflows/project-governance.yml").read_text()
    assert "requirements_profile=requirements/cpu.txt" in (ROOT / "setup.sh").read_text()
    assert "requirements_profile=requirements.txt" in (ROOT / "setup.sh").read_text()
