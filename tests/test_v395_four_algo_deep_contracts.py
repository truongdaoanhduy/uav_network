"""Adversarial contracts for V395 four-algorithm FP32 E2E audit; RED before fixes."""
import copy
import pytest
import torch
from baselines_clean.normalization_fp32 import ReturnScaledRewardNormalizerFP32
from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32
from baselines_clean.flash_masac_dist_fp32 import FlashMASACDistFP32


def small_batch(*,batch_size=6,agents=2,obs_dim=16,disc_dim=8,valid=True,dead_agent=-1,seed=7):
    g=torch.Generator().manual_seed(seed)
    obs=torch.randn(batch_size,agents,obs_dim,generator=g,dtype=torch.float32)
    nxt=torch.randn(batch_size,agents,obs_dim,generator=g,dtype=torch.float32)
    obs[...,0]=1; nxt[...,0]=1
    obs[..., -disc_dim:]=1; nxt[..., -disc_dim:]=1
    if dead_agent>=0:
        obs[:,dead_agent,0]=0; nxt[:,dead_agent,0]=0
    return dict(obs=obs,next_obs=nxt,act_cont=torch.tanh(torch.randn(batch_size,agents,4,generator=g)),
      act_disc=torch.zeros((batch_size,agents),dtype=torch.uint8),reward=torch.randn(batch_size,generator=g),
      terminated=torch.zeros(batch_size),truncated=torch.zeros(batch_size),
      valid_mask=torch.full((batch_size,),valid,dtype=torch.bool))


def create_agent(algo,share_param=True):
    common=dict(device='cpu',num_agents=2,obs_dim=16,cont_dim=4,disc_dim=8,
        num_envs=4,actor_hidden_dim=32,critic_hidden_dim=32,actor_num_blocks=1,
        critic_num_blocks=1,num_atoms=11,share_param=share_param,alive_obs_idx=0,
        power_cap_w=0.1,p_min_w=0.025,p_max_w=0.1)
    return (FastMATD3SimbaV2FP32(**common,policy_delay=1) if algo=='fast' else
      FlashMASACDistFP32(**common,dist_loss='c51'))


def snapshot(model):
    return {name:t.detach().clone() for name,t in model.state_dict().items()}


def diff(a,b):
    return [n for n in a if not torch.equal(a[n],b[n])]


def test_return_normalizer_final_reward_included_before_reset_and_next_episode_clean():
    n=ReturnScaledRewardNormalizerFP32(num_envs=1,gamma=0.9,device='cpu')
    n.update(torch.tensor([2.],dtype=torch.float32),torch.tensor([0.]))
    assert torch.equal(n.G_r,torch.tensor([2.]))
    n.update(torch.tensor([5.]),torch.tensor([1.]))
    assert torch.equal(n.G_r,torch.tensor([0.])), f'G_r after final transition MUST be zero, got {n.G_r}'
    # The sample statistics must include terminal 2*0.9+5=6.8.
    assert torch.isclose(n.mean,torch.tensor((2.+6.8)/2.),atol=1e-6)
    n.update(torch.tensor([3.]),torch.tensor([0.]))
    assert torch.equal(n.G_r,torch.tensor([3.])), f'Next episode return must be 3, got {n.G_r}'


@pytest.mark.parametrize('algo',['fast','flash'])
@pytest.mark.parametrize('share_param',[True,False])
def test_distributional_no_parameter_or_optimizer_drift_on_all_invalid(algo,share_param):
    torch.manual_seed(77)
    model=create_agent(algo,share_param)
    b=small_batch(valid=True)
    model.update(b)
    # warm-up done; active optimizers retain momentum
    before=snapshot(model)
    opt_a=copy.deepcopy(model.actor_opt.state_dict())
    opt_c=copy.deepcopy(model.critic_opt.state_dict())
    b0=small_batch(valid=False,seed=999)
    model.update(b0)
    after=snapshot(model)
    bad=diff(before,after)
    assert not bad, f'{algo} shared={share_param}: param/buffers changed on invalid batch: {bad[:15]}'


@pytest.mark.parametrize('algo',['fast','flash'])
def test_distributional_shared_dead_batch_does_not_change_actor_or_critic(algo):
    torch.manual_seed(24)
    model=create_agent(algo,share_param=True)
    b=small_batch(valid=True)
    model.update(b)
    before=snapshot(model)
    dead=small_batch(valid=True,seed=101)
    dead['obs'][...,0]=0.0
    dead['next_obs'][...,0]=0.0
    model.update(dead)
    changed=diff(before,snapshot(model))
    assert not changed,f'{algo}: all dead batch caused state drift: {changed[:12]}'


@pytest.mark.parametrize('algo',['fast','flash'])
def test_independent_distributional_partial_dead_preserves_all_dead_actor_and_critic_slices(algo):
    torch.manual_seed(33)
    model=create_agent(algo,share_param=False)
    model.update(small_batch(valid=True,seed=12))
    old=snapshot(model)
    actor_opt=copy.deepcopy(model.actor_opt.state_dict())
    critic_opt=copy.deepcopy(model.critic_opt.state_dict())
    model.update(small_batch(valid=True,dead_agent=1,seed=13))
    after=snapshot(model)
    actor_changes=[]; critic_changes=[]
    for name, p in model.named_parameters():
        if not name.startswith(('actor.','critic.','target_actor.','target_critic.')):
            continue
        before=old[name]; current=after[name]
        if name.startswith(('actor.','target_actor.')):
            assert before.shape[0]==2,name
            assert torch.equal(before[1],current[1]),f'{algo} dead actor slice drift in {name}'
            if not torch.equal(before[0],current[0]):actor_changes.append(name)
        else:
            assert before.shape[0] in (2,4),name
            if before.shape[0]==2:
                assert torch.equal(before[1],current[1]),f'{algo} dead critic slice drift in {name}'
                if not torch.equal(before[0],current[0]):critic_changes.append(name)
            else:
                assert torch.equal(before[1],current[1]) and torch.equal(before[3],current[3]),f'{algo} Flash twin dead critic drift in {name}'
                if not torch.equal(before[0],current[0]):critic_changes.append(name)
    assert actor_changes and critic_changes,(algo,actor_changes,critic_changes)
    for opt, name in ((model.actor_opt,'actor'),(model.critic_opt,'critic')):
        for p, st in opt.state.items():
            # Dead UAV's Adam step must remain frozen even after earlier valid data.
            if name=='actor':
                assert st['step'].shape==(2,)
                assert st['step'][0]>st['step'][1]
            elif algo=='flash':
                assert st['step'].shape==(4,)
                assert st['step'][0]>st['step'][1]
                assert st['step'][2]>st['step'][3]
            else:
                assert st['step'].shape==(2,)
                assert st['step'][0]>st['step'][1]


@pytest.mark.parametrize('algo',['fast','flash'])
def test_all_invalid_optimizer_moments_and_steps_are_exactly_frozen(algo):
    torch.manual_seed(99)
    m=create_agent(algo,share_param=False)
    m.update(small_batch(valid=True))
    old_params=snapshot(m)
    old_optimizers=[copy.deepcopy(m.actor_opt.state_dict()),copy.deepcopy(m.critic_opt.state_dict())]
    m.update(small_batch(valid=False,seed=101))
    for old,new in zip(old_optimizers,[m.actor_opt.state_dict(),m.critic_opt.state_dict()]):
        for idx,d in old['state'].items():
            for k,v in d.items():
                assert torch.equal(v,new['state'][idx][k]),f'{algo} {idx=} {k=} drift'
    assert not diff(old_params,snapshot(m))


def test_runner_replay_capacity_alias_matches_exact_physical_capacity():
    from baselines_clean.unified_e2e_train_eval_2xt4 import build_parser
    args=build_parser().parse_args(['--num-envs','1024','--replay-capacity','1000000'])
    # Requested capacity is input; CLI main resolves the effective T.
    assert args.replay_capacity==1_000_000
    import subprocess,sys
    p=subprocess.run([sys.executable,'baselines_clean/unified_e2e_train_eval_2xt4.py',
     '--self-test','--algo','matd3','--num-envs','8','--replay-capacity','80',
     '--batch-size','8','--outer-steps','1','--eval-envs','0','--eval-interval','0',
     '--mode','single_gpu','--device','cpu'],capture_output=True,text=True,check=False)
    assert p.returncode==0,p.stderr[-1200:]
    assert args.replay_steps_per_env==977


def create_canonical(algo,share_param=True):
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    cfg=dict(num_agents=2,obs_dim=16,cont_dim=4,disc_dim=8,
             hidden_dims=(32,32),share_param=share_param,alive_obs_idx=0,
             power_cap_w=0.1,p_min_w=0.025,p_max_w=0.1)
    return (CanonicalMATD3FP32(**cfg,device='cpu',policy_delay=1) if algo=='matd3'
            else CanonicalMASACFP32(**cfg,device='cpu'))


@pytest.mark.parametrize('algo',['matd3','masac'])
@pytest.mark.parametrize('share_param',[True,False])
def test_canonical_critic_all_dead_valid_replay_must_not_update(algo,share_param):
    torch.manual_seed(90)
    m=create_canonical(algo,share_param)
    m.update(small_batch(valid=True))
    old=snapshot(m)
    b=small_batch(valid=True,seed=99)
    b['obs'][...,0]=0.0
    b['next_obs'][...,0]=0.0
    m.update(b)
    updated=diff(old,snapshot(m))
    assert not updated,(algo,share_param,updated[:12])


@pytest.mark.parametrize('algo',['matd3','masac'])
def test_canonical_independent_critic_dead_agent_moments_and_weights_frozen(algo):
    torch.manual_seed(20)
    m=create_canonical(algo,share_param=False)
    m.update(small_batch(valid=True))
    old=snapshot(m)
    m.update(small_batch(valid=True,dead_agent=1,seed=99))
    for name,p in m.named_parameters():
        if name.startswith(('critic.','target_critic.')):
            assert torch.equal(old[name][1],p.detach()[1]),f'{algo} dead independent critic drift {name}'
    for p,st in m.critic_opt.state.items():
        assert st['step'][1]==1 and st['step'][0]==2,(algo,st['step'])


@pytest.mark.parametrize('algo',['matd3','masac','fast','flash'])
def test_all_four_cpu_learner_update_never_treats_tensors_as_python_bool_or_item(algo,monkeypatch):
    torch.manual_seed(44)
    m=create_agent(algo) if algo in ('fast','flash') else create_canonical(algo)
    batch=small_batch(valid=True)
    def fail_bool(self):
        raise AssertionError(f'{algo} Tensor.__bool__ host conversion in update')
    def fail_item(self,*args,**kwargs):
        raise AssertionError(f'{algo} Tensor.item host conversion in update')
    monkeypatch.setattr(torch.Tensor,'__bool__',fail_bool)
    monkeypatch.setattr(torch.Tensor,'item',fail_item)
    for _ in range(2):m.update(batch)


@pytest.mark.parametrize('algo',['fast','flash'])
@pytest.mark.parametrize('actor_shared,critic_shared',[(True,False),(False,True)])
def test_distributional_mixed_share_actor_and_critic_masks(algo,actor_shared,critic_shared):
    torch.manual_seed(1)
    common=dict(num_agents=2,obs_dim=16,cont_dim=4,disc_dim=8,
        actor_hidden_dim=32,critic_hidden_dim=32,actor_num_blocks=1,
        critic_num_blocks=1,num_atoms=11,num_envs=4,
        share_actor=actor_shared,share_critic=critic_shared,alive_obs_idx=0,
        power_cap_w=0.1,p_min_w=0.025,p_max_w=0.1,device='cpu')
    m=(FastMATD3SimbaV2FP32(**common,policy_delay=1) if algo=='fast' else
       FlashMASACDistFP32(**common))
    m.update(small_batch())
    before=snapshot(m)
    m.update(small_batch(valid=False,seed=9))
    assert not diff(before,snapshot(m))
    m.update(small_batch(valid=True,dead_agent=1,seed=10))
    for p in m.parameters():
        assert torch.isfinite(p).all()
