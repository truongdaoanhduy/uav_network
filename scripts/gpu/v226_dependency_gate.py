"""Kaggle host-safe preflight: verify OUR exact installed dependencies.

Kaggle contains many optional preinstalled packages that need not be mutually
compatible with the pinned UAV runtime (e.g. torchvision vs torch).  A global
`pip check` is preserved as evidence, NOT a fatal project dependency test.
"""
from __future__ import annotations

import importlib
from importlib import metadata
from pathlib import Path
import subprocess
import sys

PROJECT_PINS = {
    'torch': '2.7.1+cu118',
    'warp-lang': '1.18.0+cu12',
    'numpy': '2.2.6',
    'PyYAML': '6.0.4',
    'SimPy': '4.1.2',
    'wandb': '0.31.2',
    'wandb-workspaces': '0.4.13',
    'huggingface-hub': '1.33.0',
    'matplotlib': '3.10.9',
    'nbformat': '5.10.4',
}


def verify_project_pins(version_lookup=None):
    """Fail closed on wrong/missing packages from requirements.txt, not unrelated Kaggle extras."""
    lookup = version_lookup or metadata.version
    found = {}
    for distribution, expected in PROJECT_PINS.items():
        try:
            actual = lookup(distribution)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f'Project dependency is missing: {distribution}=={expected}') from exc
        if actual != expected:
            raise RuntimeError(f'Project dependency drift: {distribution}=={actual}, expected {expected}')
        found[distribution] = actual
    return found


def smoke_import_runtime(importer=None):
    """Check important imports, including the exact learner, without changing training."""
    load = importer or importlib.import_module
    modules = ('torch','warp','numpy','yaml','wandb','huggingface_hub',
               'uav_network.algorithms.baselines.canonical_continuous',
               'zhang_xue.gpu.mission_v80')
    for module in modules:
        try:
            load(module)
        except Exception as exc:
            raise RuntimeError(f'Critical UAV runtime module failed import: {module}') from exc
    return modules


def audit_host_pip_check(output_path:Path, *, python:str=sys.executable, runner=None):
    """Record full Kaggle host conflicts, but don't treat optional host packages as OUR error."""
    invoke = runner or subprocess.run
    completed = invoke([python,'-m','pip','check'],capture_output=True,text=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text((completed.stdout or '')+(completed.stderr or ''),encoding='utf-8')
    return {'exit_code':int(completed.returncode),
            'log_file':str(output_path),
            'project_pins_already_verified':True}
