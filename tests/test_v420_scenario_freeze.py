"""New scenario identity preserves three historical locks and baseline parameters."""
import hashlib
import json
from pathlib import Path
import pytest
from scripts.maintenance import verify_scenario_lock_v420 as lock

ROOT=Path(__file__).resolve().parents[1]


def test_current_v420_scenario_and_all_immutable_ancestors():
    assert lock.check_lock(ROOT,ROOT/lock.DEFAULT_LOCK)==[]


def fixture(tmp_path,monkeypatch):
    (tmp_path/'env').mkdir();source=tmp_path/'env/world.py';source.write_text('X=1\n')
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    parent=dict(profile={'rf_max_w':.1,'single_seed':44,'ds_aoi_eta':0.},
        frozen_prefixes=['env'],source_suffixes=['.py'],files={'env/world.py':digest(source)},symbols=[])
    ancestry=tmp_path/'parent.json';ancestry.write_text(json.dumps(parent))
    monkeypatch.setattr(lock,'ANCESTORS',{'parent.json':digest(ancestry)})
    child=dict(parent,schema='V420_SCENARIO_LOCK_V1',
        parent={'path':'parent.json','sha256':digest(ancestry)})
    path=tmp_path/'child.json';path.write_text(json.dumps(child))
    assert lock.check_lock(tmp_path,path)==[]
    return path,child


@pytest.mark.parametrize('change',['source','new_source','parent','profile','inventory','escape'])
def test_child_rejects_drift_and_incomplete_inventory(tmp_path,monkeypatch,change):
    path,child=fixture(tmp_path,monkeypatch)
    if change=='source':(tmp_path/'env/world.py').write_text('X=2\n')
    elif change=='new_source':(tmp_path/'env/new.py').write_text('Y=2\n')
    elif change=='parent':(tmp_path/'parent.json').write_text('{}')
    elif change=='profile':child['profile']['rf_max_w']=1.
    elif change=='inventory':child['files']={}
    else:child['files']['../outside.py']='0'*64
    path.write_text(json.dumps(child))
    if change=='escape':
        with pytest.raises(ValueError,match='Unsafe'):lock.check_lock(tmp_path,path)
    else:assert lock.check_lock(tmp_path,path)
