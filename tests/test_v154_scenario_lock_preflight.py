"""V154 scenario-first fail-closed gate against silent H900->H1000 drift."""
from __future__ import annotations
import subprocess
import sys
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CLI=ROOT/'scripts/maintenance/v154_scenario_lock_preflight.py'

def run_case(tmp_path,algorithm,steps,override=False):
    dest=tmp_path/(f"{algorithm}_{steps}_{override}.json")
    args=[sys.executable,str(CLI),'--algorithm',algorithm,
          '--episode-steps',str(steps),'--output',str(dest)]
    if override:args+=['--runtime-set','pd=0.99']
    cp=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
    return cp,json.loads(dest.read_text())

def test_h900_both_canonical_learner_names_pass(tmp_path):
    for algo in ('masac','matd3'):
        cp,data=run_case(tmp_path,algo,900)
        assert cp.returncode==0,cp.stdout+cp.stderr
        assert data['status']=='PASS_SCENARIO_H900'
        assert data['blocker_keys']==[]
        assert len(data['checks'])>=15

def test_v151_h1000_is_blocked_not_silently_accepted(tmp_path):
    cp,data=run_case(tmp_path,'masac',1000)
    assert cp.returncode==2
    assert data['status']=='BLOCKED_NOT_FROZEN_V103'
    assert 'EXACT_TRAINING_HORIZON_H900' in data['blocker_keys']

def test_runtime_overrides_block_without_modifying_yaml(tmp_path):
    cp,data=run_case(tmp_path,'matd3',900,override=True)
    assert cp.returncode==2
    assert 'NO_DYNAMIC_SCENARIO_OVERRIDE' in data['blocker_keys']
