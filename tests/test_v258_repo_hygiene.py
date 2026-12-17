"""Repository hygiene contracts, independent of the historical experiment archive."""
from pathlib import Path
import os
import subprocess

from scripts.maintenance.check_repo_hygiene import path_issues, audit_inventory

ROOT = Path(__file__).resolve().parents[1]


def test_v258_generated_artifacts_are_not_allowed_in_new_commits():
    for path in ('docs/new_run/result.jsonl','audits/new_run/trace.log',
                 'docs/new_run/plot.png','reports/run/checkpoint.pt',
                 'docs/new_run/data.csv','docs/new_run/raw.zip',
                 'docs/new_run/metrics.json','docs/new_run/figure.svg',
                 'outputs/epoch.json','wandb/run.txt','new-root-report.md'):
        assert path_issues(path), path
    for path in ('docs/README.md', 'docs/archive/V119_RELEASE_README_VI.md',
                 'scripts/maintenance/another_audit.py', 'tests/test_example.py',
                 'research/zhang_xue/configs/example.yaml','requirements/cpu.txt',
                 'LICENSE', 'CITATION.cff'):
        assert not path_issues(path), path


def test_v258_historical_evidence_is_counted_but_not_misreported_as_clean():
    tracked = ['README.md','docs/a.jsonl','docs/b.log','docs/c.png',
               'audits/test.zip','docs/archive/README.md']
    summary = audit_inventory(tracked)
    assert summary['tracked_files'] == len(tracked)
    assert summary['historical_generated_artifacts'] == 4
    assert summary['generated_artifacts_by_extension'] == {
        '.jsonl':1,'.log':1,'.png':1,'.zip':1}
    assert summary['root_legacy_documents'] == []


def test_v258_root_has_one_active_readme_and_legacy_docs_archived():
    assert not (ROOT/'README_START_HERE_V128_VI.md').exists()
    assert not (ROOT/'V119_RELEASE_README_VI.md').exists()
    assert not (ROOT/'V121_RELEASE_README_VI.md').exists()
    for p in ('README_START_HERE_V128_VI.md','V119_RELEASE_README_VI.md',
              'V121_RELEASE_README_VI.md','SOURCE_EMBEDDED_SHA256_V73.txt'):
        assert (ROOT/'docs/archive'/p).is_file()
    assert (ROOT/'docs/INSTALL.md').is_file()
    assert (ROOT/'docs/v258_repository_hygiene/MAIN_HYGIENE_AUDIT_VI.md').is_file()
    workflow=(ROOT/'.github/workflows/project-governance.yml').read_text()
    assert 'check_repo_hygiene.py --enforce-new --base' in workflow
    assert 'git merge-base HEAD origin/main' in workflow
    readme=(ROOT/'README.md').read_text()
    assert '[Installation](docs/INSTALL.md)' in readme
    index=(ROOT/'docs/INDEX.md').read_text()
    for old in ('V119_RELEASE_README_VI.md','V121_RELEASE_README_VI.md','README_START_HERE_V128_VI.md'):
        assert f'archive/{old}' in index


def test_v258_setup_respects_gpu_cpu_pins_and_old_readonly_flags(tmp_path):
    script=(ROOT/'setup.sh').read_text()
    assert 'requirements/cpu.txt' in script and 'requirements.txt' in script
    assert 'pip install -e' not in script
    assert 'pip install -r "$root/$requirements_profile"' in script
    assert 'install_warp_compat.py' not in script
    # The pinned Warp 1.20.1 runtime requires Python >=3.11; the
    # standalone algorithm packages can still support Python 3.10.
    assert '(3,11)<=v<=(3,12)' in script
    assert 'scripts/maintenance/check_active_baseline_v420.py' in script
    assert 'scenario_v267_energy220k' not in script
    preflight=(ROOT/'scripts/maintenance/check_active_baseline_v420.py').read_text()
    assert 'CanonicalMATD3FP32' in preflight and 'CanonicalMASACFP32' in preflight
    assert 'from zhang_xue.environment.core import ZhangXue7NodePacketEnv' not in script
    p=subprocess.run(['bash','setup.sh','--gpu','--dry-run'],cwd=ROOT,
                     text=True,capture_output=True,timeout=10,check=True)
    assert 'requirements.txt' in p.stdout
    p=subprocess.run(['bash','setup.sh','--install','--dry-run'],cwd=ROOT,
                     text=True,capture_output=True,timeout=10,check=True)
    assert 'requirements/cpu.txt' in p.stdout
    p=subprocess.run(['bash','setup.sh','--cpu-gate-v67','--dry-run'],cwd=ROOT,
                     text=True,capture_output=True,timeout=10,check=True)
    assert 'cpu_gate_v67=true' in p.stdout
    p=subprocess.run(['bash','setup.sh','--help'],cwd=ROOT,
                     text=True,capture_output=True,timeout=10,check=True)
    assert '--qa' in p.stdout


def test_v258_setup_rejects_invalid_python_before_writing_venv(tmp_path):
    setup=tmp_path/'setup.sh';setup.write_text((ROOT/'setup.sh').read_text())
    shim=tmp_path/'fake_python';shim.write_text('#!/bin/sh\nexit 23\n');shim.chmod(0o755)
    p=subprocess.run(['bash','setup.sh','--install'],cwd=tmp_path,
                     text=True,capture_output=True,timeout=10,
                     env={**os.environ,'PYTHON':str(shim)})
    assert p.returncode != 0
    assert 'Python' in p.stderr
    assert not (tmp_path/'.venv').exists()


def test_v258_local_test_imports_take_precedence_over_site_packages():
    from importlib.util import find_spec
    spec = find_spec('tests.test_v200_flex_baseline_and_eval')
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).resolve() == (ROOT/'tests/test_v200_flex_baseline_and_eval.py').resolve()
