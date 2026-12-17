"""The opt-in V422 source must remain pinned without re-sealing its V421 parent."""
import json
from pathlib import Path
import shutil


def test_v422_lock_rejects_modified_opt_in_source(monkeypatch,tmp_path):
    from scripts.maintenance import verify_scenario_lock_v422 as guard
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/guard.LOCK).read_text())
    names=[guard.LOCK,guard.PARENT,*data['files']]
    for name in names:
        dst=tmp_path/name;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,dst)
    monkeypatch.setattr(guard,'check_v421',lambda root:[])
    assert guard.check(tmp_path)==[]
    p=tmp_path/'baselines_clean/events_v422.py'
    p.write_text(p.read_text()+'\n# modified\n')
    assert any('events_v422.py' in error for error in guard.check(tmp_path))
