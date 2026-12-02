"""V213 opt-in regularizer contract tests. Never weaken original V212 lock."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import torch

from scripts.gpu.v196_profile_setup import select_canonical_independent
from scripts.gpu.v213_ackermann_preg_ablation import PRE_TANH_L2, AckermannPRegMATD3
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
from uav_network.algorithms.configuration.loader import load_learner_config

ROOT=Path(__file__).resolve().parents[1]
def _args(reg):
    return SimpleNamespace(algorithm='matd3',v213_matd3_pre_tanh_reg=reg,independent_bmm=True)

def test_default_vanilla_unchanged_and_optin_is_distinct():
    assert select_canonical_independent(_args(False)) is IndependentBMMMATD3
    assert select_canonical_independent(_args(True)) is AckermannPRegMATD3
    assert issubclass(AckermannPRegMATD3,IndependentBMMMATD3)
    assert PRE_TANH_L2==0.001

def test_v212_source_scenario_stay_exact():
    exp={'uav_network/algorithms/baselines/canonical_continuous.py':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135',
         'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml':'8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'}
    for p,h in exp.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h

def test_ackermann_auxiliary_loss_has_recovery_gradient():
    r=torch.tensor([1.0,3.0,-3.0],requires_grad=True)
    preg=PRE_TANH_L2*r.square().mean()
    g=torch.autograd.grad(preg,r)[0]
    assert torch.allclose(g,2*PRE_TANH_L2*r/3)
    assert g[1]>0 and g[2]<0

def test_real_learner_gpu_or_cpu_warm_start_critic_and_actor_update():
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    dev='cuda:0' if torch.cuda.is_available() else 'cpu'
    model=AckermannPRegMATD3(cfg,553,553*6,device=dev)
    assert model.policy_delay==2
    assert all(x.param_groups[0]['lr']==3e-4 for x in model.actor_opts+model.critic_opts)
    b=8
    ob=torch.zeros(b,6,553,device=dev)
    ob[:,:,9]=1
    st=ob.reshape(b,-1)
    batch={'observation':ob,'next_observation':ob.clone(),'state':st,'next_state':st.clone(),
           'continuous':torch.zeros(b,6,2,device=dev),'reward':torch.ones(b,device=dev),
           'terminated':torch.zeros(b,device=dev)}
    first=model.update(batch)
    assert 'actor_loss' not in first
    second=model.update(batch)
    assert 'actor_loss' in second and 'v213_pre_tanh_l2_penalty' in second
    assert second['v213_pre_tanh_l2_penalty']>=0
    assert all(torch.isfinite(p).all() for p in model.parameters())
