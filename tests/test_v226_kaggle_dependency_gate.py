"""Regression for Kaggle version 377221285: global pip check is nonzero on Python3.13."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu import v226_dependency_gate as gate


def test_exact_project_pins_pass_with_expected_version_metadata():
    assert gate.verify_project_pins(lambda n:gate.PROJECT_PINS[n]) == gate.PROJECT_PINS


@pytest.mark.parametrize('name',list(gate.PROJECT_PINS))
def test_wrong_project_dependency_is_fatal(name):
    def lookup(n):return '0.0.0' if n==name else gate.PROJECT_PINS[n]
    with pytest.raises(RuntimeError,match='Project dependency drift'):
        gate.verify_project_pins(lookup)


def test_kaggle_system_package_conflicts_logged_but_not_fatal(tmp_path):
    # These conflict messages are reproduced from the ACTUAL Kaggle run log.
    warning=('torchvision 0.26.0+cu130 has requirement torch==2.11.0, '
             'but you have torch 2.7.1+cu118.\n'
             'ydata-profiling 4.18.4 has requirement matplotlib<=3.10,>=3.5, '
             'but you have matplotlib 3.10.9.\n')
    def fake_run(argv,**kwargs):
        assert argv[-3:]==['-m','pip','check']
        assert kwargs['capture_output'] and kwargs['text']
        return SimpleNamespace(returncode=1,stdout=warning,stderr='')
    out=tmp_path/'host_pip_check_nonfatal.log'
    result=gate.audit_host_pip_check(out,runner=fake_run)
    assert result['exit_code']==1
    assert out.read_text()==warning
    assert result['project_pins_already_verified']


def test_runtime_import_smoke_detects_missing_module():
    def fake_importer(name):
        if name=='warp': raise ModuleNotFoundError('warp')
        return object()
    with pytest.raises(RuntimeError,match='Critical UAV runtime module failed import: warp'):
        gate.smoke_import_runtime(fake_importer)


def test_legacy_tracker_overshoot_fix_stays_intact():
    from scripts.gpu.v184_wandb_metadata import completed_episodes
    assert completed_episodes({'train/training_episodes_completed':20030},20000,envs=4096)==20030
    with pytest.raises(ValueError):
        completed_episodes({'train/training_episodes_completed':24096},20000,envs=4096)


def test_v226_generator_patches_only_bootstrap_and_ids():
    from scripts.gpu.v226_build_kaggle_notebook import build
    nb=build(commit='a'*40)
    assert nb['nbformat']==4 and len(nb['cells'])==9
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell_{i}','exec')
    src=lambda index:''.join(nb['cells'][index]['source'])
    assert "SOURCE_COMMIT = '"+'a'*40+"'" in src(1)
    assert "SOURCE_BRANCH = 'experiment/v226-kaggle-377221285-pipcheck-hotfix-20261202'" in src(1)
    assert 'audit_host_pip_check' in src(3) and 'verify_project_pins' in src(3)
    assert "subprocess.run([sys.executable,'-m','pip','check'],check=True)" not in src(3)
    assert "'--parameter-sharing'" in src(5)
    assert "'--replay-backend','cuda_compact_fp32'" in src(5)
    assert 'v193_dual_gpu_pool_eval' in src(6)
    assert "V226_FULLFLOW_STATUS.json" in src(6)
    assert 'Val100' in src(0) and 'Test1000' in src(0)


def test_v226_bad_pin_does_not_generate():
    from scripts.gpu.v226_build_kaggle_notebook import build
    with pytest.raises(ValueError):build(commit='not-a-sha')
