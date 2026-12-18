"""V423 pins its own BN+MAC dispatch without editing ancestor scenario locks."""
import json,shutil
from pathlib import Path


def test_new_runtime_lock_accepts_source_and_rejects_changed_model(monkeypatch,tmp_path):
    from scripts.maintenance import verify_scenario_lock_v423 as guard
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/guard.LOCK).read_text())
    for name in [guard.LOCK,guard.PARENT,*data["files"]]:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,p)
    monkeypatch.setattr(guard,"check_v422",lambda root:[])
    assert guard.check(tmp_path)==[]
    p=tmp_path/"baselines_clean/models_v423.py";p.write_text(p.read_text()+"\n# modified\n")
    assert any("models_v423.py" in e for e in guard.check(tmp_path))


def test_standalone_guard_cli_works_without_project_pythonpath(tmp_path):
    import os,subprocess,sys
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy();env.pop("PYTHONPATH",None)
    result=subprocess.run([sys.executable,str(root/"scripts/maintenance/verify_scenario_lock_v423.py"),
                           "--check"],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr+result.stdout
