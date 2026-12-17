"""V169: a fresh Vast Python environment must be provisioned from one requirements file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"


def dependency_lines(path: Path = REQUIREMENTS, seen: set[Path] | None = None) -> set[str]:
    """Resolve nested pin files; V260 core and optional extras are separate."""
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        raise AssertionError(f"Recursive requirements include: {path}")
    seen.add(path)
    result = set()
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            result.update(dependency_lines(path.parent / line[3:].strip(), seen.copy()))
        else:
            result.add(line)
    return result


def test_pip_requirements_installs_both_local_python_packages():
    packages = dependency_lines()
    assert "-e ." in packages, "Missing editable install of uav_network (algorithm core)"
    assert "-e ./research/zhang_xue" in packages, "Missing editable scenario package"


def test_pip_requirements_pins_vast_training_core_and_separates_observability():
    packages = dependency_lines()
    assert "torch==2.7.1+cu118" in packages
    assert "numpy==2.2.6" in packages
    assert "PyYAML==6.0.4" in packages
    assert "SimPy==4.1.2" in packages
    assert "pytest==9.2.0" in packages
    assert "wandb==0.31.2" not in packages
    assert "huggingface-hub==1.33.0" not in packages
    optional = dependency_lines(ROOT / "requirements/extras.txt")
    assert "wandb==0.31.2" in optional
    assert "huggingface-hub==1.33.0" in optional
    assert "matplotlib==3.10.9" in optional


def test_pip_requirements_uses_cuda12_warp_compatible_with_r550():
    packages = dependency_lines()
    assert "--extra-index-url https://download.pytorch.org/whl/cu118" in packages
    assert (
        "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.20.1/"
        "warp_lang-1.20.1%2Bcu12-py3-none-manylinux_2_28_x86_64.whl#sha256=14042fd2f40010f0a1a2cc4d1e5458b27612861a23585127ea34c826b822014f"
    ) in packages
    assert not any(line.startswith("warp-lang==") for line in packages)


def test_pip_requirements_does_not_mutate_gpu_algorithm_or_scenario_sources():
    for file in (ROOT / "pyproject.toml", ROOT / "research/zhang_xue/pyproject.toml"):
        assert file.is_file()
    assert (ROOT / "scripts/gpu/v157_launch.py").is_file()
