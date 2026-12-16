"""The sharded runner must not depend on an editable upstream installation."""
from scripts.maintenance import run_full_regression_v417 as runner


def test_fresh_shard_can_import_pinned_reference_tree(tmp_path,monkeypatch):
    upstream=tmp_path/'third_party/UavNetSim'
    upstream.mkdir(parents=True)
    (upstream/'recheck_pinned_reference.py').write_text('VALUE=17\n')
    (tmp_path/'test_reference_import.py').write_text(
        'from recheck_pinned_reference import VALUE\n'
        'def test_reference_import():\n    assert VALUE==17\n')
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    assert runner.run(tmp_path/'results',20)==0
