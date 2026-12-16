"""V419 changes two physics files and preserves all V418 scientific settings."""
import hashlib,json
from pathlib import Path
import pytest
from scripts.maintenance.verify_scenario_lock_v419 import check_lock,PARENT_SHA256
ROOT=Path(__file__).resolve().parents[1]
LOCK="research/zhang_xue/SCENARIO_LOCK_V419.json"
PARENT="research/zhang_xue/SCENARIO_LOCK_V418.json"
ANCESTOR="research/zhang_xue/SCENARIO_LOCK_V417.json"

def test_v419_current_lock_preserves_418_ancestry_and_exact_change_scope():
    from scripts.maintenance.verify_scenario_lock_v420 import check_lock as current_check
    assert current_check(ROOT,ROOT/'research/zhang_xue/SCENARIO_LOCK_V420.json')==[]
    p=json.loads((ROOT/PARENT).read_text());n=json.loads((ROOT/LOCK).read_text())
    assert hashlib.sha256((ROOT/PARENT).read_bytes()).hexdigest()==PARENT_SHA256
    assert p["profile"]==n["profile"]
    changed={f for f,h in p["files"].items() if n["files"].get(f)!=h}
    assert changed=={
      "research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py",
      "research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py"}
    assert set(n["files"])-set(p["files"])=={"scripts/maintenance/verify_scenario_lock_v419.py"}

@pytest.mark.parametrize("change",["file","parent","ancestor","new_source","escape"])
def test_v419_rejects_drift(tmp_path,change):
    for name in [PARENT,ANCESTOR]:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/name).read_bytes())
    p=tmp_path/"env";p.mkdir();f=p/"world.py";f.write_text("X=1\n")
    j={"schema":"V419_SCENARIO_LOCK_V1","parent":{"path":PARENT,"sha256":PARENT_SHA256},
       "files":{"env/world.py":hashlib.sha256(f.read_bytes()).hexdigest()},
       "frozen_prefixes":["env"],"source_suffixes":[".py"],"symbols":[]}
    if change=="file":f.write_text("X=2\n")
    if change=="parent":(tmp_path/PARENT).write_text("{}")
    if change=="ancestor":(tmp_path/ANCESTOR).write_text("{}")
    if change=="new_source":(p/"new.py").write_text("Y=1\n")
    if change=="escape":j["files"]["../bad.py"]="0"*64
    m=tmp_path/"lock.json";m.write_text(json.dumps(j))
    if change=="escape":
        with pytest.raises(ValueError,match="Unsafe"):check_lock(tmp_path,m)
    else:assert check_lock(tmp_path,m)
