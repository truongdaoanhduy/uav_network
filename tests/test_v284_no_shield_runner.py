"""No training/eval mismatch: Zhang-only penalty world, force XY, learned radio."""
import json,subprocess,sys
from pathlib import Path
import pytest
from scripts.gpu.run_v284_zhang_reward_no_shield import build_command
ROOT=Path(__file__).resolve().parents[1]

def test_separate_launcher_and_locked_reward_action():
    cmd=build_command(['--algorithm','matd3','--output','/tmp/no_shield.json'])
    assert '--zhang-reward-no-shield' in cmd and '--zhang-force-action' in cmd
    assert '--learned-communication' in cmd
    with pytest.raises(ValueError):
        build_command(['--algorithm','matd3','--strict-braking-terminate','--output','/tmp/a.json'])
    with pytest.raises(ValueError):
        build_command(['--algorithm','matd3','--zhang-reward-no-shield','--output','/tmp/a.json'])

def test_cpu_runner_train_and_eval_no_shield(tmp_path):
    result_path=tmp_path/'v284.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','3','--steps','8',
        '--batch-size','8','--learning-starts','8','--replay-capacity','64',
        '--updates-per-step','2','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(result_path)])
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=130)
    assert p.returncode==0,p.stderr[-1000:]+p.stdout[-900:]
    d=json.loads(result_path.read_text())
    assert d['world_params']['zhang_reward_no_shield'] is True
    assert d['world_params']['zhang_force_action'] is True
    assert d['heldout_evaluation']['world_params_zhang_reward_no_shield'] is True
    assert d['heldout_evaluation']['world_params_zhang_force_action'] is True
    assert d['feasible_66cand_shield'] is False
    assert d['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert d['zhang_penalty_event_counts']['pair_agent_violations']>=0
    assert d['integration_pass'] and d['learning_updates_executed']
    assert d['world_steps']==8 and d['heldout_evaluation']['completed_episodes']==2
