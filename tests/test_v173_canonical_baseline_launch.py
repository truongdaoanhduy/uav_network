"""V173 canonical-only launch contract; V157/V172 frozen baselines unchanged."""
from __future__ import annotations
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/'scripts/gpu/v173_canonical_baseline_launch.py'


def module():
    spec=importlib.util.spec_from_file_location('v173_canonical',ENTRY)
    obj=importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(obj)
    return obj


def plan_for(*flags,dirpath):
    run=subprocess.run([sys.executable,str(ENTRY),'--algorithm','both',
            '--offline-ok','--runs-dir',str(dirpath),*flags],cwd=ROOT,
            capture_output=True,text=True,timeout=30)
    return run


def parse_json_objects(text):
    decoder=json.JSONDecoder();objs=[];idx=0
    while idx<len(text):
        while idx<len(text) and text[idx].isspace():idx+=1
        if idx<len(text):
            obj,idx=decoder.raw_decode(text,idx)
            objs.append(obj)
    return objs




def test_v173_full_checkpoint_disk_budget_fail_closed():
    m=module()
    required=m.full_state_min_free_bytes(replay_capacity=500000,obs_dim=553)
    assert required>30*(1024**3)
    with pytest.raises(RuntimeError,match='disk|storage|space'):
        m.require_checkpoint_disk_budget(22*1024**3,required)
    m.require_checkpoint_disk_budget(required,required)


def test_v173_rejects_bad_horizon_and_wrong_algorithm(tmp_path):
    for flags in (('--steps','900'),('--algorithm','fake'),('--episodes','0')):
        p=subprocess.run([sys.executable,str(ENTRY),'--offline-ok',
             '--runs-dir',str(tmp_path/'new'),*flags],cwd=ROOT,
             capture_output=True,text=True,timeout=20)
        assert p.returncode!=0
        assert not (tmp_path/'new').exists()





def test_v173_resume_requires_consistent_orig_path(tmp_path):
    m=module()
    with pytest.raises(SystemExit):
        m.parse_args(['--resume-state',str(tmp_path/'x.pt')])
    with pytest.raises(SystemExit):
        m.parse_args(['--resume-state',str(tmp_path/'x.pt'),
                      '--resume-save-checkpoint',str(tmp_path/'model.pt'),
                      '--algorithm','both','--checkpoint-interval','100'])
