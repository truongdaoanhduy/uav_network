"""V291 target decision is exactly m(F)>=0.95 as specified by Zhang."""
from pathlib import Path
import json
import subprocess

import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288, apply_zhang_reward_v288

ROOT=Path(__file__).resolve().parents[1]
V290=ROOT/'research/zhang_xue/configs/scenario_v290_zhang_vmax50_h1000_h50_b20_t40.yaml'
V291=ROOT/'research/zhang_xue/configs/scenario_v291_zhang_confirm95_h1000_h50_b20_t40.yaml'


def _world(device='cpu',envs=2):
    params=GPUWorldV80Params.from_yaml(V291,envs=envs,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,r_tp=0.0,emit_pooled_observation=False,
        # Isolate the historical local Eq28 threshold, as the V288 formula
        # tests do. Current C3/truth-gated defaults have separate regressions.
        enforce_xue_blackout_c3_v395=False,zhang_require_truth_v395=False,
        zhang_once_per_cell_v387=False,
        scenario_overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance'])
    return WarpParallelMissionV288(params)


def _set_counts(w,cid,p,n,receiver=0,origin=0,env=0):
    net=w.network.state
    wp.to_torch(net.ledger_pos)[env,receiver,origin,cid]=p
    wp.to_torch(net.ledger_neg)[env,receiver,origin,cid]=n
    wp.to_torch(net.ledger_gen)[env,receiver,origin,cid]=1


def test_scenario_diff_only_confirmation_threshold_and_removed_u_constraint():
    old=[x for x in V290.read_text().splitlines() if x.strip() and not x.startswith('#')]
    new=[x for x in V291.read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(old)==len(new)
    differences=[(x,y) for x,y in zip(old,new) if x!=y]
    assert differences==[('confirm_th: 0.90','confirm_th: 0.95'),
                         ('ds_uncertainty_ceiling: 0.20','ds_uncertainty_ceiling: 1.00')]
    p=GPUWorldV80Params.from_yaml(V291,envs=1,device='cpu',seed=44)
    assert p.confirm_th==0.95 and p.ds_uncertainty_ceiling==1.0 and p.v_max_mps==50
    old_p=GPUWorldV80Params.from_yaml(V290,envs=1,device='cpu',seed=44)
    assert old_p.confirm_th==0.90 and old_p.ds_uncertainty_ceiling==0.20


def test_launcher_and_checkpoint_separation():
    from scripts.gpu.run_v291_zhang_confirm95 import build_command,SCENARIO
    from scripts.gpu.run_v290_zhang_vmax50_bn import build_command as old_build
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV290Vmax50HiddenBNMATD3,ZhangV291ZhangConfirm95MATD3
    old=old_build(['--algorithm','matd3','--output','/tmp/old.json'])
    new=build_command(['--algorithm','matd3','--output','/tmp/new.json'])
    assert old[old.index('--scenario')+1]==str(V290)
    assert new[new.index('--scenario')+1]==str(SCENARIO)
    assert new.count('--zhang-confirm95-v291')==1
    assert '--zhang-confirm95-v291' not in old
    assert ZhangV291ZhangConfirm95MATD3.checkpoint_format!=ZhangV290Vmax50HiddenBNMATD3.checkpoint_format
    with pytest.raises(ValueError):build_command(['--algorithm','matd3','--zhang-confirm95-v291','--output','/tmp/n.json'])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_eq28_upcross_mF_95_not_u_threshold(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w=_world(device,envs=2)
    assert w.params.confirm_th==0.95
    # DS single positive -> mF=.8, uncertainty=.2; not discovered.
    for e in range(2):_set_counts(w,12,1,0,env=e)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discoveries']).cpu().tolist()==[0,0]
    # Two positive -> mF=.96, U=.04; crosses the paper's .95 threshold.
    for e in range(2):_set_counts(w,12,2,0,env=e)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discoveries']).cpu().tolist()==[1,1]
    assert wp.to_torch(w.buffers['v288_discovery_bonus']).cpu().tolist()==[10.,10.]
    apply_zhang_reward_v288(w)
    assert float(wp.to_torch(w.buffers['v288_discovery_bonus']).sum().cpu())==0.


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_gcs_confirm95_on_true_and_false_cells_not_u_limited(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w=_world(device,envs=1)
    # Force truth for cell0 target and cell1 non-target, with GCS-based DS:
    # mF(1 positive)=.8 <.95; mF(2 positive)=.96 >=.95.
    wp.to_torch(w.buffers['truth'])[0,:]=0
    wp.to_torch(w.buffers['truth'])[0,0]=1
    _set_counts(w,0,1,0,receiver=6)
    _set_counts(w,1,1,0,receiver=6)
    def step():
        ctrl=torch.zeros((1,6,2),dtype=torch.float32,device=device)
        dst=torch.zeros((1,6),dtype=torch.int32,device=device)
        w.step(wp.from_torch(ctrl),wp.from_torch(dst))
    step()
    assert wp.to_torch(w.buffers['gcs_tp'])[0,0].item()==0
    assert wp.to_torch(w.buffers['gcs_fp'])[0,1].item()==0
    _set_counts(w,0,2,0,receiver=6)
    _set_counts(w,1,2,0,receiver=6)
    step()
    assert wp.to_torch(w.buffers['gcs_tp'])[0,0].item()==1
    assert wp.to_torch(w.buffers['gcs_fp'])[0,1].item()==1


def test_v291_cpu_train_eval(tmp_path):
    from scripts.gpu.run_v291_zhang_confirm95 import build_command
    out=tmp_path/'v291.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','6',
        '--horizon','10','--batch-size','8','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(out)])
    process=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=170)
    assert process.returncode==0,process.stdout[-1500:]+process.stderr[-2800:]
    data=json.loads(out.read_text())
    assert data['status']=='V84_ROLLOUT_COMPLETED' and data['integration_pass']
    assert data['world_params']['confirm_th']==0.95
    assert data['world_params']['ds_uncertainty_ceiling']==1.0
    assert data['zhang_confirm95_v291'] and data['zhang_reward_align_v288']
    assert data['algorithm_variant']=='v291_zhang_confirm95_hidden_bn_matd3'
    assert data['updates']>0 and data['heldout_evaluation']['completed_episodes']==2


def test_ds_simplex_makes_old_uncertainty_gate_redundant_at_both_thresholds():
    """Independent analytic reference for Zhang Eq17 with mf=me=.8.

    This demonstrates the removed U<=0.20 condition was ALREADY redundant
    for valid m(F)>=.90, rather than promising an artificial score gain.
    """
    for p in range(0,14):
        for n in range(0,14):
            f=0.2**p
            e=0.2**n
            den=f+e-f*e
            mF=e*(1-f)/den
            mE=f*(1-e)/den
            mU=e*f/den
            assert abs(mF+mE+mU-1.0)<1.e-11
            for threshold in (0.90,0.95):
                if mF>=threshold:
                    assert mU<=1-threshold+1.e-12
                    assert mU<=0.20
    # For this fixed integer-count DS model there is no state strictly
    # between 0.90 and 0.95. This is an important model-specific finding,
    # not a general assertion about continuous belief maps.
    values=[]
    for p in range(14):
        for n in range(14):
            f=0.2**p;e=0.2**n
            values.append(e*(1-f)/(e+f-e*f))
    assert not any(0.9<=v<0.95 for v in values)
