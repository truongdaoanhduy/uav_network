"""V293 subset counts: 15 targets, 10 rectangular buildings, 3 radio blackouts."""
from pathlib import Path
import json,subprocess
import pytest,torch,warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'research/zhang_xue/configs/scenario_v292_zhang_amax10_vmax50_confirm95.yaml'
NEW=ROOT/'research/zhang_xue/configs/scenario_v293_t15_b10_no_network3.yaml'

def world(device='cpu',envs=8,seed=44):
    p=GPUWorldV80Params.from_yaml(NEW,envs=envs,device=device,seed=seed,
         zhang_force_action=True,zhang_reward_no_shield=True,r_tp=0.0,emit_pooled_observation=False,
         scenario_overrides=['w_loc_team=0.0','exploration_reward_mode=ds_ignorance',
             'enable_peer_dissemination=true','enable_data_mule_forwarding=true'])
    return WarpParallelMissionV288(p)

def test_only_three_scenario_settings_changed_and_old_still_valid():
    a=[x for x in OLD.read_text().splitlines() if x.strip() and not x.startswith('#')]
    b=[x for x in NEW.read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(a)==len(b)
    assert [(x,y) for x,y in zip(a,b) if x!=y]==[
       ('num_buildings: 20','num_buildings: 10'),
       ('num_blackouts: 7','num_blackouts: 3'),
       ('num_targets: 40','num_targets: 15')]
    p=GPUWorldV80Params.from_yaml(NEW,envs=1,device='cpu',seed=44)
    q=GPUWorldV80Params.from_yaml(OLD,envs=1,device='cpu',seed=44)
    assert (p.num_targets,p.num_buildings,p.num_blackouts)==(15,10,3)
    assert (q.num_targets,q.num_buildings,q.num_blackouts)==(40,20,7)
    assert p.v_max_mps==q.v_max_mps==50.0
    assert p.a_max_mps2==q.a_max_mps2==10.0
    assert p.confirm_th==q.confirm_th==0.95
    assert p.horizon==q.horizon==1000


def test_prohibit_arbitrary_unsupported_geometry_counts():
    from zhang_xue.configuration.loader import load_scenario
    from dataclasses import replace
    orig=load_scenario(NEW)
    for changes in ({'num_buildings':9},{'num_targets':14}, {'num_blackouts':4}):
        with pytest.raises(ValueError):replace(orig,**changes)


def test_launcher_provenance_and_checkpoint_distinct():
    from scripts.gpu.run_v293_smaller_scenario import build_command,SCENARIO
    from scripts.gpu.run_v292_zhang_amax10 import build_command as old_cmd
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV292Acceleration10MATD3,ZhangV293SmallerSceneMATD3
    argv=['--algorithm','matd3','--output','/tmp/a.json']
    x=build_command(argv);y=old_cmd(argv)
    assert x[x.index('--scenario')+1]==str(SCENARIO)
    assert y[y.index('--scenario')+1]==str(OLD)
    assert '--zhang-smaller-scene-v293' in x and '--zhang-smaller-scene-v293' not in y
    assert ZhangV292Acceleration10MATD3.checkpoint_format!=ZhangV293SmallerSceneMATD3.checkpoint_format
    with pytest.raises(ValueError):build_command(argv+['--zhang-smaller-scene-v293'])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_reset_buildings_blackouts_targets_valid_and_actor_95d(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w=world(device,envs=16)
    assert len(w.buildings)==10 and len(w.blackouts)==3
    assert tuple(w.blackout_wp.shape)==(16*3,3)
    assert tuple(w.build_wp.shape)[0]==16*10
    mask=wp.to_torch(w.buffers['target_legal_mask']).bool()
    truth=wp.to_torch(w.buffers['truth'])
    assert torch.equal(truth.sum(-1),torch.full((16,),15,dtype=truth.sum(-1).dtype,device=device))
    assert torch.all((truth.bool()&~mask)==0)
    assert (wp.to_torch(w.buffers['geometry_error'])==0).all()
    reservoir=wp.to_torch(w.buffers['target_reservoir'])
    assert reservoir.shape==(16,15)
    assert all(int(torch.unique(reservoir[e]).numel())==15 for e in range(16))
    centers=eq26_footprint_from_world_v287(w,learner_device=device)
    assert tuple(centers.shape)==(16,6,40)  # 20 fixed slots, 10 unused padded
    r=centers.reshape(16,6,20,2)
    assert torch.all(r[:,:,10:]==1.0)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_reward_and_collision_counter_finite_through_real_trajectory(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w=world(device,envs=8)
    ctrl=torch.zeros((8,6,2),device=device,dtype=torch.float32)
    dest=torch.full((8,6),2,device=device,dtype=torch.int32)
    for step in range(12):
        ctrl[...,0]=1.0
        w.step(wp.from_torch(ctrl),wp.from_torch(dest))
        rew=wp.to_torch(w.buffers['reward'])
        comp=wp.to_torch(w.buffers['reward_components'])
        assert torch.isfinite(rew).all() and torch.isfinite(comp).all()
        torch.testing.assert_close(rew,comp.sum(-1),atol=1.e-3,rtol=1e-5)
        assert (wp.to_torch(w.buffers['zhang_violations'])>=0).all()
        assert (wp.to_torch(w.buffers['battery'])>=0).all()


def test_cpu_integrated_matd3_and_heldout(tmp_path):
    from scripts.gpu.run_v293_smaller_scenario import build_command
    out=tmp_path/'v293.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','6',
        '--horizon','10','--batch-size','8','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(out)])
    run=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=170)
    assert run.returncode==0,run.stderr[-3500:]+run.stdout[-1800:]
    result=json.loads(out.read_text())
    assert result['status']=='V84_ROLLOUT_COMPLETED' and result['integration_pass']
    assert result['zhang_smaller_scene_v293']
    assert result['world_params']['num_targets']==15
    assert result['world_params']['num_buildings']==10
    assert result['world_params']['num_blackouts']==3
    assert result['actor_observation_dim']==95
    assert result['algorithm_variant']=='v293_zhang_t15_b10_blackout3_hidden_bn_matd3'
    assert result['updates']>0 and result['heldout_evaluation']['completed_episodes']==2
    assert 'full15_success' in result['heldout_evaluation']['metrics']
    assert 'full40_success' not in result['heldout_evaluation']['metrics']
