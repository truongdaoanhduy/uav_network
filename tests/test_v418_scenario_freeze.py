"""Scenario drift is detected; V417 provenance remains immutable."""
import copy
import hashlib
import json
from pathlib import Path
import pytest
from scripts.maintenance.verify_scenario_lock_v418 import check_lock,PARENT_SHA256
ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/"research/zhang_xue/SCENARIO_LOCK_V418.json"

def test_current_v418_snapshot_and_parent():
    from scripts.maintenance.verify_scenario_lock_v420 import check_lock as active_check
    assert active_check(ROOT,ROOT/"research/zhang_xue/SCENARIO_LOCK_V420.json")==[]
    p=ROOT/"research/zhang_xue/SCENARIO_LOCK_V417.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==PARENT_SHA256

@pytest.mark.parametrize("mutation",["missing","changed","parent","escape","new_source"])
def test_v418_rejects_drift_without_changing_real_source(tmp_path,mutation):
    parent="research/zhang_xue/SCENARIO_LOCK_V417.json"
    p=tmp_path/parent;p.parent.mkdir(parents=True)
    p.write_bytes((ROOT/parent).read_bytes())
    (tmp_path/"env").mkdir()
    f=tmp_path/"env/world.py";f.write_text("X=1\n")
    j={"schema":"V418_SCENARIO_LOCK_V1","parent":{"path":parent,"sha256":PARENT_SHA256},
       "files":{"env/world.py":hashlib.sha256(f.read_bytes()).hexdigest()},
       "frozen_prefixes":["env"],"source_suffixes":[".py"],"symbols":[]}
    if mutation=="missing":f.unlink()
    if mutation=="changed":f.write_text("X=2\n")
    if mutation=="parent":p.write_text("{}")
    if mutation=="escape":j["files"]["../escape.py"]="0"*64
    if mutation=="new_source":(tmp_path/"env/new.py").write_text("Y=1\n")
    m=tmp_path/"lock.json";m.write_text(json.dumps(j))
    if mutation=="escape":
        with pytest.raises(ValueError,match="Unsafe"):check_lock(tmp_path,m)
    else:assert check_lock(tmp_path,m)
