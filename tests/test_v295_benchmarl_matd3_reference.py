"""Independent synthetic mathematical oracles for Lowe MADDPG + Ackermann MATD3."""
from pathlib import Path
import json,subprocess
import pytest
import torch
from torch import nn

from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.benchmarl_matd3_reference import BenchMARLMATD3Reference
from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV293SmallerSceneMATD3

ROOT=Path(__file__).resolve().parents[1]

def make(device='cpu',**kwargs):
    torch.manual_seed(44)
    c=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
    return BenchMARLMATD3Reference(c,95,570,device,**kwargs)

def batch(B=16,device='cpu',rewards='team'):
    g=torch.Generator().manual_seed(50)
    obs=torch.rand((B,6,95),generator=g).to(device)
    obs[...,9]=1.
    obs[...,10]=1.
    obs[...,-3:]=torch.tensor([1.,1.,1.],device=device)
    nxt=obs.clone()
    reward=torch.linspace(0.,1.,B,device=device)
    if rewards=='per_agent':reward=reward[:,None].expand(B,6).clone()
    return dict(observation=obs,next_observation=nxt,
                state=obs.reshape(B,-1),next_state=nxt.reshape(B,-1),
                continuous=torch.zeros((B,6,2),device=device),
                destination=torch.zeros((B,6),device=device,dtype=torch.long),
                reward=reward,terminated=torch.zeros((B,),device=device))

def test_paper_architecture_and_torchrl_maddpg_is_not_twin_q():
    v=make()
    assert v.num_uavs==6 and len(v.actors)==6
    assert len(v.critics_q1)==len(v.critics_q2)==6
    assert len(v.target_actors)==len(v.target_q1)==len(v.target_q2)==6
    assert v.gamma==.99 and v.policy_delay==2 and v.tau==.005
    assert v.target_noise_std==.2 and v.target_noise_clip==.5
    assert v.reward_mode=='shared_team' and v.actor_pre_tanh_regularization==.001
    for actor,q1,q2 in zip(v.actors,v.critics_q1,v.critics_q2):
        assert [type(m) for m in actor]==[nn.Linear,nn.ReLU,nn.Linear,nn.ReLU,nn.Linear]
        assert actor[0].in_features==95 and actor[-1].out_features==2
        assert q1[0].in_features==q2[0].in_features==582
        assert q1[-1].out_features==q2[-1].out_features==1
        assert not any(isinstance(m,nn.BatchNorm1d) for m in actor.modules())
        assert q1[-1].weight.data_ptr()!=q2[-1].weight.data_ptr()
    with pytest.raises(ValueError,match='locked'):
        BenchMARLMATD3Reference(v.config,55,330)

def test_tanh_action_and_zero_oracle_fixed_legal_comm():
    v=make();b=batch(8)
    b['observation'][...,-3:]=torch.tensor([1.,0.,0.])
    a=v.act_batch(b['observation'],deterministic=True,return_tensors=True)
    assert a.continuous.shape==(8,6,2)
    assert ((a.continuous<=1.)&(a.continuous>=-1.)).all()
    assert torch.equal(a.destination,torch.zeros((8,6),dtype=torch.long))
    b['observation'][...,-3:]=torch.tensor([1.,1.,1.])
    a=v.act_batch(b['observation'],deterministic=True,return_tensors=True)
    assert torch.equal(a.destination,torch.ones((8,6),dtype=torch.long))
    b['observation'][:,0,9]=0
    a=v.act_batch(b['observation'],deterministic=True,return_tensors=True)
    assert torch.equal(a.destination[:,0],torch.zeros(8,dtype=torch.long))
    assert (a.continuous[:,0]==0).all()

def test_target_min_q_and_peragent_reward_exact_math():
    v=make(reward_mode='per_agent');b=batch(8,rewards='per_agent')
    with torch.no_grad():
        for i in range(6):
            for critic,constant in ((v.target_q1[i],-i-1.),(v.target_q2[i],i+10.)):
                for p in critic.parameters():p.zero_()
                critic[-1].bias.fill_(constant)
    b['reward'][:,:]=torch.arange(6).float()
    b['terminated'][:4]=1.
    w=v._validated(b)
    ys=v._targets(w)
    for i,y in enumerate(ys):
        torch.testing.assert_close(y[:4],torch.full_like(y[:4],float(i)))
        torch.testing.assert_close(y[4:],torch.full_like(y[4:],i-0.99*(i+1)))
    # Scalar reward is explicitly rejected in per-agent configuration.
    b['reward']=torch.ones(8)
    with pytest.raises(ValueError,match='Per-agent reward'):
        v._validated(b)

def test_critic_update_exact_min_Q_and_terminal_oracle():
    v=make(actor_pre_tanh_regularization=0)
    b=batch(8)
    with torch.no_grad():
        for online in list(v.critics_q1)+list(v.critics_q2):
            for p in online.parameters():p.zero_()
        for i in range(6):
            for net,val in ((v.target_q1[i],-10.),(v.target_q2[i],100.)):
                for p in net.parameters():p.zero_()
                net[-1].bias.fill_(val)
    b['reward'].fill_(2.)
    b['terminated'][:4]=1.
    for opt in v.critic_opts:
        for group in opt.param_groups:group['lr']=0.
    r=v.update(b)
    expected=2*((torch.tensor([2.]*4+[2.-9.9]*4))**2).mean().item()
    assert r['critic_loss']==pytest.approx(expected,abs=1e-4)
    assert 'actor_loss' not in r

def test_actor_delayed_critic_every_step_target_only_on_delay():
    v=make();b=batch()
    old_actor=v.actors[0][-1].weight.detach().clone()
    old_target=v.target_actors[0][-1].weight.detach().clone()
    old_critic=v.critics_q1[0][-1].weight.detach().clone()
    a=v.update(b)
    assert v.updates==1 and 'actor_loss' not in a
    assert torch.equal(old_actor,v.actors[0][-1].weight)
    assert torch.equal(old_target,v.target_actors[0][-1].weight)
    assert not torch.equal(old_critic,v.critics_q1[0][-1].weight)
    a=v.update(b)
    assert v.updates==2 and 'actor_loss' in a
    assert 'motion_saturation_fraction' in a
    assert not torch.equal(old_actor,v.actors[0][-1].weight)
    assert not torch.equal(old_target,v.target_actors[0][-1].weight)
    actor_2=v.actors[0][-1].weight.detach().clone()
    t_2=v.target_actors[0][-1].weight.detach().clone()
    a=v.update(b)
    assert v.updates==3 and 'actor_loss' not in a
    assert torch.equal(v.actors[0][-1].weight,actor_2)
    assert torch.equal(v.target_actors[0][-1].weight,t_2)

def test_other_agents_actions_fixed_during_actor_gradient():
    v=make();b=batch(4);v.actors[0].train()
    obs=b['observation'];actions=b['continuous'];state=b['state']
    z=v.actors[0](obs[:,0]);own=torch.tanh(z)
    full=actions.detach().clone();full[:,0]=own
    assert torch.equal(full[:,1:],actions[:,1:])
    f=v.critics_q1[0](torch.cat([state,full.flatten(1)],dim=-1)).sum()
    g=torch.autograd.grad(f,z)[0]
    assert torch.isfinite(g).all()
    assert g.shape==(4,2)
    assert not any(p.grad is not None for actor in v.actors[1:] for p in actor.parameters())

def test_target_all_agent_smoothing_clipped_and_alive_mask():
    v=make();o=batch(8)['next_observation'];o[:,2,9]=0.
    with torch.no_grad():
        a=v._target_joint_action(o)
    assert a.shape==(8,6,2) and (a.abs()<=1.).all()
    assert (a[:,2]==0.).all()

def test_checkpoint_replay_and_baseline_isolation(tmp_path):
    v=make();v.update(batch());v.update(batch())
    x=batch(3)['observation'];old=v.act_batch(x,deterministic=True,return_tensors=True)
    path=tmp_path/'matd3.pt';v.save(path)
    w=BenchMARLMATD3Reference.load(path)
    new=w.act_batch(x,deterministic=True,return_tensors=True)
    torch.testing.assert_close(old.continuous,new.continuous)
    assert torch.equal(old.destination,new.destination)
    assert w.updates==2
    prior=ZhangV293SmallerSceneMATD3(v.config,95,570)
    assert prior.checkpoint_format!=v.checkpoint_format
    # Explicitly reject historic hybrid checkpoint even when it is loadable.
    bad=tmp_path/'hybrid.pt';prior.save(bad)
    with pytest.raises(ValueError,match='Not a V295'):
        BenchMARLMATD3Reference.load(bad)

def test_launcher_fixed_mac_and_matd3_full_pipeline(tmp_path):
    from scripts.gpu.run_v295_matd3_reference import build_command
    from scripts.gpu.run_v293_smaller_scenario import build_command as old_command
    args=['--algorithm','matd3','--output',str(tmp_path/'v295.json')]
    cmd=build_command(args)
    assert '--matd3-reference-v295' in cmd
    assert '--learned-communication' not in cmd
    assert '--zhang-actor-hidden-bn-v289' not in cmd
    assert '--zhang-reward-align-v288' in cmd
    assert '--zhang-smaller-scene-v293' in cmd
    assert '--learned-communication' in old_command(args)
    assert cmd[cmd.index('--uniform-warmup-transitions')+1]=='4096'
    with pytest.raises(ValueError):build_command(args+['--learned-communication'])
    ext=['--allow-experimental-physics','--world-device','cpu','--learner-device','cpu',
         '--envs','2','--steps','6','--horizon','10',
         '--batch-size','8','--learning-starts','4','--replay-capacity','32',
         '--updates-per-step','1','--seed','44','--eval-episodes','2',
         '--eval-seed','55','--uniform-warmup-transitions','4']
    proc=subprocess.run(build_command(args+ext),cwd=ROOT,text=True,capture_output=True,timeout=165)
    assert proc.returncode==0,proc.stderr[-3500:]+proc.stdout[-1200:]
    j=json.loads((tmp_path/'v295.json').read_text())
    assert j['status']=='V84_ROLLOUT_COMPLETED' and j['integration_pass']
    assert j['world_params']['num_targets']==15 and j['world_params']['num_buildings']==10
    assert j['world_params']['num_blackouts']==3 and j['actor_observation_dim']==95
    assert not j['learned_communication'] and j['matd3_reference_v295']
    assert j['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert j['updates']>0 and j['heldout_evaluation']['completed_episodes']==2


def test_actor_uses_q1_not_q2_after_equal_q1_critic_updates():
    # Both models have identical Actors and Q1 and target Q1/Q2.
    # Mutate only ONLINE Q2 of test model: TD3 actor must still produce
    # identical Actor parameters after controlled random draws.
    baseline=make(actor_pre_tanh_regularization=0.)
    alternative=make(actor_pre_tanh_regularization=0.)
    with torch.no_grad():
        for p in alternative.critics_q2[0].parameters():
            p.add_(2.)
    x=batch(16)
    for step in (1,2):
        torch.manual_seed(8123+step)
        baseline.update(x)
        torch.manual_seed(8123+step)
        alternative.update(x)
    for a,b in zip(baseline.actors.parameters(),alternative.actors.parameters()):
        torch.testing.assert_close(a,b,rtol=0.,atol=0.)


def test_paper_per_agent_rewards_yield_agent_specific_targets():
    v=make(reward_mode='per_agent')
    x=batch(5,rewards='per_agent')
    x['reward']=torch.arange(6,dtype=torch.float32).expand(5,6)
    x['terminated']=torch.ones(5)
    ys=v._targets(v._validated(x))
    assert len(ys)==6
    for i in range(6):
        torch.testing.assert_close(ys[i],torch.full((5,),float(i)))


def test_archived_gpu_comparator_rejects_mismatched_seeds_or_world():
    from scripts.gpu.compare_v295_reference_to_v293 import compare
    base=json.loads((ROOT/'docs/V293_SMALLER_SCENARIO/v293_gpu_e1024s1000.json').read_text())
    trial=json.loads((ROOT/'docs/V295_BENCHMARL_MADDPG_MATD3_REFERENCE/v295_gpu_e1024s1000.json').read_text())
    result=compare(base,trial)
    assert result['training_seed']==44 and result['heldout_seed']==55
    assert result['V295']['outside_AoI_count']==5_001_765
    assert result['no_claim_of_convergence_or_causal_isolation']
    tampered=dict(trial,seed=45)
    with pytest.raises(ValueError,match='seed'):
        compare(base,tampered)
    tampered=dict(trial,world_params=dict(trial['world_params'],num_targets=30))
    with pytest.raises(ValueError,match='world_params'):
        compare(base,tampered)
    tampered=dict(trial,learner_hyperparameters=dict(trial['learner_hyperparameters'],tau=.01))
    with pytest.raises(ValueError,match='learner_hyperparameters'):
        compare(base,tampered)
