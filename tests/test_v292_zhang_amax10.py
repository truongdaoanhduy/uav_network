"""V292: the ONLY scene change from V291 is acceleration 5->10m/s²."""
from pathlib import Path
import json
import subprocess
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'research/zhang_xue/configs/scenario_v291_zhang_confirm95_h1000_h50_b20_t40.yaml'
NEW=ROOT/'research/zhang_xue/configs/scenario_v292_zhang_amax10_vmax50_confirm95.yaml'

def make_world(scene=NEW,device='cpu',envs=2):
    p=GPUWorldV80Params.from_yaml(scene,envs=envs,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False,
        scenario_overrides=['w_loc_team=0.0','exploration_reward_mode=ds_ignorance'])
    return WarpParallelMissionV288(p)

def test_yaml_only_accel_and_other_frozen_config():
    a=[x for x in OLD.read_text().splitlines() if x.strip() and not x.startswith('#')]
    b=[x for x in NEW.read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(a)==len(b)
    assert [(x,y) for x,y in zip(a,b) if x!=y]==[('a_max_mps2: 5.0','a_max_mps2: 10.0')]
    old=GPUWorldV80Params.from_yaml(OLD,envs=1,device='cpu',seed=44)
    new=GPUWorldV80Params.from_yaml(NEW,envs=1,device='cpu',seed=44)
    assert old.a_max_mps2==5.0 and new.a_max_mps2==10.0
    assert old.v_max_mps==new.v_max_mps==50.
    assert old.dt_s==new.dt_s==1.
    assert new.confirm_th==0.95 and new.ds_uncertainty_ceiling==1.
    assert new.num_buildings==20 and new.num_targets==40 and new.num_blackouts==7
    assert new.horizon==1000


def test_launcher_flags_and_checkpoint_isolation():
    from scripts.gpu.run_v291_zhang_confirm95 import build_command as old_build
    from scripts.gpu.run_v292_zhang_amax10 import build_command as new_build,SCENARIO
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV291ZhangConfirm95MATD3,ZhangV292Acceleration10MATD3
    args=['--algorithm','matd3','--output','/tmp/out.json']
    old=old_build(args);new=new_build(args)
    assert old[old.index('--scenario')+1]==str(OLD)
    assert new[new.index('--scenario')+1]==str(SCENARIO)
    assert new.count('--zhang-amax10-v292')==1
    assert new.count('--zhang-confirm95-v291')==1
    assert '--zhang-amax10-v292' not in old
    assert ZhangV291ZhangConfirm95MATD3.checkpoint_format != ZhangV292Acceleration10MATD3.checkpoint_format
    with pytest.raises(ValueError):new_build(args+['--zhang-amax10-v292'])




def test_cpu_end_to_end_matd3_train_and_heldout(tmp_path):
    from scripts.gpu.run_v292_zhang_amax10 import build_command
    output=tmp_path/'v292.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','6',
        '--horizon','10','--batch-size','8','--learning-starts','4',
        '--replay-capacity','32','--updates-per-step','1','--seed','44',
        '--eval-episodes','2','--eval-seed','55','--output',str(output)])
    r=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=160)
    assert r.returncode==0, r.stderr[-3000:]+'\n'+r.stdout[-1000:]
    j=json.loads(output.read_text())
    assert j['status']=='V84_ROLLOUT_COMPLETED' and j['integration_pass']
    assert j['zhang_amax10_v292'] and j['zhang_confirm95_v291']
    assert j['world_params']['a_max_mps2']==10.0 and j['world_params']['v_max_mps']==50.0
    assert j['algorithm_variant']=='v292_zhang_amax10_hidden_bn_matd3'
    assert j['updates']>0 and j['heldout_evaluation']['completed_episodes']==2
