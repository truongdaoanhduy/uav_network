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


def test_v173_canonical_dry_run_no_side_effects(tmp_path):
    out=tmp_path/'no_created_dir'
    proc=plan_for('--episodes','2000','--steps','1000','--seed','44',dirpath=out)
    assert proc.returncode==0,proc.stderr
    assert not out.exists()
    plans=parse_json_objects(proc.stdout)
    assert len(plans)==2
    assert [p['algorithm'] for p in plans]==['masac','matd3']
    for p in plans:
        cmd=p['training_command']
        assert p['canonical_learner_file'].endswith('/canonical_continuous.py')
        assert p['canonical_lr_schedule']=='constant'
        assert cmd[cmd.index('--lr-schedule')+1]=='constant'
        assert '--v149-per-agent-alpha' not in cmd
        assert '--v147-inactive-agent-mask' not in cmd
        assert '--no-compile-networks' in cmd
        assert cmd[cmd.index('--replay-action-mode')+1]=='raw'
        assert cmd[cmd.index('--replay-device')+1]=='cpu'
        assert p['full_state_resume_enabled'] is False
        assert '--checkpoint-interval' in cmd and cmd[cmd.index('--checkpoint-interval')+1]=='0'
        assert cmd[cmd.index('--scenario')+1].endswith('scenario_v157_ds_only_1km_step1000.yaml')
        assert p['episodes']==2000 and p['steps_per_episode']==1000
    assert '--uniform-warmup-transitions' not in plans[0]['training_command']
    assert plans[1]['training_command'][plans[1]['training_command'].index('--uniform-warmup-transitions')+1]=='131072'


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


def test_v173_preserves_six_frozen_pins():
    m=module()
    assert len(m.frozen_pin_checks())==6
    assert all(m.frozen_pin_checks().values())
    assert m.SCENARIO_SHA=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'


def test_v173_execute_full_state_disk_guard_blocks_before_mkdir(tmp_path,monkeypatch):
    m=module()
    from types import SimpleNamespace
    monkeypatch.setattr(m.shutil,'disk_usage',lambda path:SimpleNamespace(free=22*1024**3))
    out=tmp_path/'must_not_create'
    with pytest.raises(RuntimeError,match='disk storage'):
        m.main(['--algorithm','masac','--offline-ok','--execute',
                '--checkpoint-interval','100','--runs-dir',str(out)])
    assert not out.exists()

def test_v173_resume_requires_consistent_orig_path(tmp_path):
    m=module()
    with pytest.raises(SystemExit):
        m.parse_args(['--resume-state',str(tmp_path/'x.pt')])
    with pytest.raises(SystemExit):
        m.parse_args(['--resume-state',str(tmp_path/'x.pt'),
                      '--resume-save-checkpoint',str(tmp_path/'model.pt'),
                      '--algorithm','both','--checkpoint-interval','100'])
