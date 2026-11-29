"""V166: V157 launcher must pin actual V147/V149 learner variants, not canonical alone."""
from __future__ import annotations
from types import SimpleNamespace
import pytest
from scripts.gpu import v157_launch as v


def args(tmp_path):
    return SimpleNamespace(runs_dir=tmp_path,require_online=False,
                           envs=1024,batch_size=2048,replay_capacity=500000)


@pytest.mark.parametrize("target", ["V147","V149"])
def test_launcher_blocks_masked_learner_drift_without_changing_canonical(monkeypatch,tmp_path,target):
    real_hash=v.hashfile
    file=getattr(v,target)
    monkeypatch.setattr(v,"hashfile",lambda path: "0"*64 if path==file else real_hash(path))
    monkeypatch.setattr(v.shutil,"disk_usage",lambda _: SimpleNamespace(free=12*1024**3))
    with pytest.raises(RuntimeError,match=f"{target}"):
        v.preflight(args(tmp_path))


def test_launcher_pins_both_actually_used_masked_variants():
    assert v.EXPECTED_V147 == v.hashfile(v.V147)
    assert v.EXPECTED_V149 == v.hashfile(v.V149)


def test_launcher_still_preserves_default_canonical_hash():
    assert v.EXPECTED_V157 == v.hashfile(v.V157)
    assert v.EXPECTED_CANONICAL == v.hashfile(v.CANONICAL)
