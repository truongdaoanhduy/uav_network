"""Adversarial contracts for V395 four-algorithm FP32 E2E audit; RED before fixes."""
import copy
import pytest
import torch
from baselines_clean.normalization_fp32 import ReturnScaledRewardNormalizerFP32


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


@pytest.mark.parametrize('algo',['matd3','masac'])
def test_canonical_cpu_learner_update_never_treats_tensors_as_python_bool_or_item(algo,monkeypatch):
    torch.manual_seed(44)
    m=create_canonical(algo)
    batch=small_batch(valid=True)
    def fail_bool(self):
        raise AssertionError(f'{algo} Tensor.__bool__ host conversion in update')
    def fail_item(self,*args,**kwargs):
        raise AssertionError(f'{algo} Tensor.item host conversion in update')
    monkeypatch.setattr(torch.Tensor,'__bool__',fail_bool)
    monkeypatch.setattr(torch.Tensor,'item',fail_item)
    for _ in range(2):m.update(batch)
