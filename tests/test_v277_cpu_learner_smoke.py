"""Portable CPU smoke for V277 learner -> Warp -> replay -> deterministic heldout."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('algorithm,mode,actor_bn', [
    ('matd3','ds_lean353',True),
    ('masac','ds_lean353',False),
    ('masac','full553',False),
])
def test_actual_cpu_train_rollout_and_heldout(tmp_path,algorithm,mode,actor_bn):
    output=tmp_path/f'{algorithm}_{mode}.json'
    cmd=[
        sys.executable,'scripts/gpu/run_v81_real_rollout.py',
        '--algorithm',algorithm,
        '--scenario','research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml',
        '--learner-config','configs/learners/v85_canonical_matd3_masac_baseline.yaml',
        '--baseline-mode','canonical_continuous','--replay-action-mode','raw',
        '--allow-experimental-physics', '--actor-observation-mode',mode,
        '--world-device','cpu','--learner-device','cpu',
        '--envs','1','--steps','2','--horizon','3',
        '--batch-size','2','--learning-starts','10',
        '--replay-capacity','16','--updates-per-step','1',
        '--allow-no-updates','--eval-episodes','1','--eval-seed','55',
        '--output',str(output),
    ]
    if actor_bn: cmd.append('--matd3-actor-hidden-bn')
    environment=os.environ.copy()
    environment['PYTHONPATH']='.:src:research/zhang_xue/src'
    p=subprocess.run(cmd,cwd=ROOT,env=environment,capture_output=True,text=True,timeout=90)
    assert p.returncode==0, p.stderr[-3200:]
    result=json.loads(output.read_text())
    assert result['actor_observation_dim']==(353 if mode=='ds_lean353' else 553)
    assert result['actor_observation_mode']==mode
    assert result['integration_pass'] is True
    assert result['safety_gate_pass'] is True
    assert result['heldout_evaluation']['eval_episodes_requested']==1
    assert not result['learning_updates_executed'], 'This is an integration smoke, not training evidence'


@pytest.mark.parametrize('algorithm,actor_bn', [('matd3',True),('masac',False)])
def test_lean353_runs_real_cpu_gradient_update(tmp_path,algorithm,actor_bn):
    """Unlike the above no-update smoke, this reaches actual learner.update()."""
    output=tmp_path/f'{algorithm}_with_updates.json'
    cmd=[sys.executable,'scripts/gpu/run_v81_real_rollout.py',
         '--algorithm',algorithm,
         '--scenario','research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml',
         '--learner-config','configs/learners/v85_canonical_matd3_masac_baseline.yaml',
         '--baseline-mode','canonical_continuous','--replay-action-mode','raw',
         '--allow-experimental-physics','--actor-observation-mode','ds_lean353',
         '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','3',
         '--horizon','5','--batch-size','2','--learning-starts','2',
         '--replay-capacity','16','--updates-per-step','1',
         '--output',str(output)]
    if actor_bn:cmd.append('--matd3-actor-hidden-bn')
    environment=os.environ.copy()
    environment['PYTHONPATH']='.:src:research/zhang_xue/src'
    p=subprocess.run(cmd,cwd=ROOT,env=environment,capture_output=True,text=True,timeout=90)
    assert p.returncode==0, p.stderr[-3200:]
    result=json.loads(output.read_text())
    assert result['actor_observation_dim']==353
    assert result['learning_updates_executed'] is True
    assert result['integration_pass'] is True
