"""Exact Kaggle V182 bug regression: editable paths relative to ROOT, not /kaggle/working."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'notebooks/UAV_V182_E4096_B8192_R500K_KAGGLE_PIP_CWD.ipynb.json'


def cell(i):
    n=json.loads(NOTEBOOK.read_text())
    return ''.join(n['cells'][i]['source'])


def test_editable_paths_exist_only_when_root_is_cwd():
    req=(ROOT/'requirements.txt').read_text()
    assert '-r requirements-vast.txt' in req
    vast=(ROOT/'requirements-vast.txt').read_text()
    assert '-e .' in vast and '-e ./research/zhang_xue' in vast
    assert (ROOT/'pyproject.toml').exists()
    assert (ROOT/'research/zhang_xue/pyproject.toml').exists()


def test_v182_pip_run_sets_cwd_root():
    src=cell(2)
    tree=ast.parse(src)
    pip_runs=[]
    for node in ast.walk(tree):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
            and node.func.attr=='run'):
            if 'install_cmd' in ast.unparse(node):
                pip_runs.append(node)
    assert len(pip_runs)==1, 'pip invocation missing'
    cwd=[k.value for k in pip_runs[0].keywords if k.arg=='cwd']
    assert len(cwd)==1 and isinstance(cwd[0],ast.Name) and cwd[0].id=='ROOT', (
        'pip must run with cwd=ROOT to resolve -e ./research/zhang_xue')


def test_notebook_has_pins_and_user_safety(tmp_path):
    from scripts.maintenance.export_v182_kaggle_notebook import export
    nb=json.loads(export(tmp_path/'v182.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in nb['cells'])
    assert 'experiment/v182-kaggle-pip-cwd-fix-20261201' in code
    assert 'RUN_FULL_FLOW = False' in code
    assert 'capacity=500000' in code
    assert 'GPU_LAYOUT = "split"' in code
    assert 'kaggle_v180_launcher.log' in code
    assert 'KGAT_' not in code
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),str(i),'exec')


def test_notebook_setup_pip_failure_is_reported():
    src=cell(2)
    assert 'INSTALL_LOG' in src
    assert 'if install_result.returncode:' in src
    assert 'PIP INSTALL FAILED' in src
    assert 'ROOT = pathlib.Path("/kaggle/working/uav_network_v182")' in src
    assert 'uav_network_v180' not in src


def test_notebook_tracks_fixed_source_without_touching_frozen_files():
    from scripts.gpu.v173_canonical_baseline_launch import frozen_pin_checks
    checks=frozen_pin_checks()
    assert len(checks)==6 and all(checks.values())
    assert 'RUN_FULL_FLOW = False' in cell(1)
    assert 'ALGORITHM = "matd3"' in cell(1)
    assert 'ALLOW_OFFLINE = False' in cell(1)
    assert 'kaggle_v180_error.json' in cell(5)
