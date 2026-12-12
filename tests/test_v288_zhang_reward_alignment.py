"""Zhang Eq27/28 conceptual reward implementation with networking preserved."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def _world(device='cpu',envs=2):
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=envs,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False,
        r_tp=0.0,enforce_xue_blackout_c3_v395=False,zhang_require_truth_v395=False,
        zhang_once_per_cell_v387=False,
        scenario_overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance'])
    return WarpParallelMissionV288(p)


def _write_local_counts(world, env, cell, p, n, uav=0):
    net=world.network.state
    wp.to_torch(net.ledger_pos)[env,uav,uav,cell]=p
    wp.to_torch(net.ledger_neg)[env,uav,uav,cell]=n
    wp.to_torch(net.ledger_gen)[env,uav,uav,cell]=1


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_threshold_crossing_uncertainty_difference_and_no_repeated_bonus(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=2)
    # Set truth to ZERO on both worlds: cognitive / crossing bonuses must not
    # be conditioned on simulator oracle target location.
    wp.to_torch(w.buffers['truth']).zero_()
    _write_local_counts(w,0,23,1,0)
    _write_local_counts(w,1,23,1,0)
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    apply_zhang_reward_v288(w)
    cog=wp.to_torch(w.buffers['v288_cognitive_bonus']).cpu().clone()
    cross=wp.to_torch(w.buffers['v288_discovery_bonus']).cpu().clone()
    # First reading with mf=.8 creates uncertainty reduction, not yet enough to
    # cross tau=.9. Both worlds must give same reward independent of truth.
    assert cog[0]>0 and torch.allclose(cog[0],cog[1]);assert cross.sum()==0
    _write_local_counts(w,0,23,2,0)
    _write_local_counts(w,1,23,2,0)
    apply_zhang_reward_v288(w)
    cross=wp.to_torch(w.buffers['v288_discovery_bonus']).cpu().clone()
    assert cross.tolist()==[10.,10.]
    assert wp.to_torch(w.buffers['v288_discoveries']).cpu().tolist()==[1,1]
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discovery_bonus']).cpu().sum()==0
    assert torch.allclose(wp.to_torch(w.buffers['v288_cognitive_bonus']).cpu(),torch.zeros(2),atol=1e-4)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_negative_cognitive_delta_and_recrossing(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=1)
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    _write_local_counts(w,0,11,3,0)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[0]==10.
    # With permanent nondecaying static evidence, DS ignorance usually
    # monotonically decreases. Construct a deliberately lower previous mass to
    # verify the Eq27 signed-difference formula does NOT clamp negative deltas.
    wp.to_torch(w.buffers['v288_prev_ignorance'])[0,11]=0.0
    _write_local_counts(w,0,11,3,3)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_cognitive_bonus'])[0]<0
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[0]==0
    _write_local_counts(w,0,11,7,3)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[0]==10.


def test_v288_launcher_locks_reward_and_keeps_v287_distinct():
    from scripts.gpu.run_v288_zhang_reward_aligned import build_command
    from scripts.gpu.run_v287_zhang_eq26_footprint import build_command as base
    args=['--algorithm','matd3','--output','/tmp/v288.json']
    a=build_command(args)
    b=base(args)
    assert '--zhang-reward-align-v288' in a and '--zhang-reward-align-v288' not in b
    assert a[a.index('--actor-observation-mode')+1]=='zhang_eq26_footprint95'
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV288AlignedRewardMATD3,ZhangV287FootprintLearnedCommMATD3
    assert ZhangV288AlignedRewardMATD3.checkpoint_format != ZhangV287FootprintLearnedCommMATD3.checkpoint_format


def test_v288_cpu_train_and_heldout(tmp_path):
    from scripts.gpu.run_v288_zhang_reward_aligned import build_command
    dst=tmp_path/'v288.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
       '--world-device','cpu','--learner-device','cpu', '--envs','2',
       '--steps','5','--horizon','10','--batch-size','4','--learning-starts','4',
       '--replay-capacity','32','--updates-per-step','1','--seed','44',
       '--eval-episodes','2','--eval-seed','55','--output',str(dst)])
    run=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=170)
    assert run.returncode==0, run.stderr[-4000:]+'\n'+run.stdout[-2500:]
    j=json.loads(dst.read_text())
    assert j['status']=='V84_ROLLOUT_COMPLETED'
    assert j['actor_observation_mode']=='zhang_eq26_footprint95'
    assert j['actor_observation_dim']==95
    assert j['zhang_reward_align_v288']
    assert j['algorithm_variant']=='v288_zhang_analogy_reward_95d_matd3_learned_comm'
    assert j['baseline_mode']=='zhang95_eq27_28_29_reward_augmented_learned_comm'
    assert j['updates']>0 and j['integration_pass']
    assert j['heldout_evaluation']['completed_episodes']==2
    assert j['world_params']['w_loc_team']==0
    assert j['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert 'v288_reward_diagnostics' in j
    assert j['safety_gate_definition'].startswith('zero safety terminations')
    assert j['safety_violation_free'] == (not any(j['zhang_penalty_event_counts'].values()))
    assert j['safety_gate_pass'] == (j['safety_violation_free'] and
                                     j['termination_reason_counts']['safety_failed']==0)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_selective_reset_clears_prev_belief_bonus_but_preserves_other_world(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=2)
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    _write_local_counts(w,0,41,3,0)
    _write_local_counts(w,1,41,3,0)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discoveries']).cpu().tolist()==[1,1]
    # Reset only env=0. Env=1 must keep belief state and not re-reward.
    w.reset(np.array([1,0],dtype=np.uint8))
    assert wp.to_torch(w.buffers['v288_discoveries']).cpu().tolist()==[0,1]
    assert float(wp.to_torch(w.buffers['v288_prev_ignorance'])[0,41].cpu())==1.
    assert float(wp.to_torch(w.buffers['v288_prev_ignorance'])[1,41].cpu())<1.
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[1].item()==0.
    _write_local_counts(w,0,41,3,0)
    apply_zhang_reward_v288(w)
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[0].item()==10.
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[1].item()==0.


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_reward_sum_component_abi_and_oracle_formula(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=1)
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    _write_local_counts(w,0,34,2,0)
    apply_zhang_reward_v288(w)
    # Independent DS reference: mU = a*b / (a+b-a*b), a=0.2**pos, b=0.2**neg.
    a=0.2**2;b=0.2**0
    u=a*b/(a+b-a*b)
    expected_cognitive=30*(1-u)
    assert wp.to_torch(w.buffers['v288_cognitive_bonus'])[0].item()==pytest.approx(expected_cognitive,abs=1.e-4)
    assert wp.to_torch(w.buffers['v288_discovery_bonus'])[0].item()==10.
    reward=wp.to_torch(w.buffers['reward'])[0].item()
    components=wp.to_torch(w.buffers['reward_components'])[0].sum().item()
    assert reward==pytest.approx(expected_cognitive+10.,abs=1.e-4)
    assert components==pytest.approx(reward,abs=1.e-4)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_mission_steps_reward_components_exactly_add_to_reward(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=3)
    cont=torch.zeros((3,6,2),device=device,dtype=torch.float32)
    dest=torch.zeros((3,6),device=device,dtype=torch.int32)
    for tick in range(4):
        w.step(wp.from_torch(cont),wp.from_torch(dest))
        reward=wp.to_torch(w.buffers['reward']).cpu()
        comp=wp.to_torch(w.buffers['reward_components']).cpu()
        assert torch.isfinite(reward).all()
        torch.testing.assert_close(reward,comp.sum(dim=-1),atol=1.e-3,rtol=2.e-5)
        if tick==1:
            # No evidence leaked through route mask; V288 uses same observation as V287.
            raw=wp.to_torch(w.buffers['obs'])
            assert raw.shape[-1]==549
        w.auto_reset_gpu()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_outside_map_produces_out_of_training_range_policy_telemetry(device):
    """Document a real remaining MDP risk; this test does NOT claim it is fixed."""
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    w=_world(device,envs=1)
    wp.to_torch(w.buffers['positions'])[0,0,:2]=torch.tensor([-2000.,4500.],device=device)
    w._observe()
    raw=wp.to_torch(w.buffers['obs'])
    assert float(raw[0,0,0])==-2.0
    assert float(raw[0,0,1])==4.5
    assert float(raw[0,0,9])>4.9  # GCS distance >4.9× normalized map span.
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    local=local_ds_from_world_v280(w,learner_device=device)
    centers=eq26_footprint_from_world_v287(w,learner_device=device)
    from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
    encoded=encode_actor_observation_v277(raw,wp.to_torch(w.buffers['mask']).float(),
        'zhang_eq26_footprint95',local_ds=local,building_fov=centers)
    assert float(encoded[0,0].abs().max())>4.9
    assert bool((centers[0,0]==1).all())
