"""V166: V157 launcher must pin actual V147/V149 learner variants, not canonical alone."""
from __future__ import annotations
from types import SimpleNamespace
import pytest
from scripts.gpu import v157_launch as v


def args(tmp_path):
    return SimpleNamespace(runs_dir=tmp_path,require_online=False,
                           envs=1024,batch_size=2048,replay_capacity=500000)




def test_launcher_pins_both_actually_used_masked_variants():
    assert v.EXPECTED_V147 == v.hashfile(v.V147)
    assert v.EXPECTED_V149 == v.hashfile(v.V149)
