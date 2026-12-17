"""Canonical eval uses precisely the production Actor cohort and decoder."""
import copy
import math
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from scripts.eval_pool4000.actors import install_batched_actors
from scripts.eval_pool4000.canonical_inference_v421 import CanonicalEvalInferenceV421
from scripts.eval_pool4000.probe_precision_v421 import new_energy_totals,ENERGY_KEYS

class TinyActor(nn.Module):
    def __init__(self):
        super().__init__();self.layer=nn.Linear(91,13)
    def forward(self,obs):
        x=self.layer(obs)
        return x[...,:5].tanh(),x[...,5:]

class TinyAgent:
    num_agents=6;obs_dim=91;cont_dim=5;disc_dim=8;device=torch.device('cpu')
    def __init__(self):self.actor=TinyActor().eval()
    def eval(self):self.actor.eval();return self
    def act(self,obs,explore=False):
        cont,logits=self.actor(obs)
        # Decoder is deliberately outside Actor: it too must see canonical rows.
        xy=cont[...,:2];xy=xy/xy.norm(dim=-1,keepdim=True).clamp_min(1.)
        return torch.cat((xy,cont[...,2:]),-1),logits.argmax(-1)

def test_reference_matches_production_full_pipeline_at_the_same_logical_rows():
    torch.manual_seed(44);agent=TinyAgent();fast=copy.deepcopy(agent)
    install_batched_actors(fast,[fast.actor.state_dict()]*40,100)
    obs=torch.randn((3,6,91),dtype=torch.float32)
    indices=torch.tensor([3999,0,1])
    full=torch.zeros((4000,6,91));full[indices]=obs
    proxy=CanonicalEvalInferenceV421(agent,num_envs=3,episode_offset=3999)
    # Production evaluate_vectorized enters inference_mode for both paths.
    # Construct the models outside that context, as the real evaluator does.
    with torch.inference_mode():
        expected=fast.act(full)
        got=proxy.act(obs)
    assert all(torch.equal(g,e[indices]) for g,e in zip(got,expected)), {
        'max_cont_error':float((got[0]-expected[0][indices]).abs().max()),
        'discrete_mismatches':int((got[1]!=expected[1][indices]).sum()),
        'expected_inference':expected[0].is_inference(),
        'actual_inference':got[0].is_inference(),
    }
    assert tuple(proxy.staging.shape)==(4000,6,91)

def test_reference_chunk_partition_keeps_logical_episode_rows():
    torch.manual_seed(45);original=TinyAgent()
    whole=CanonicalEvalInferenceV421(copy.deepcopy(original),num_envs=4,episode_offset=93)
    left=CanonicalEvalInferenceV421(copy.deepcopy(original),num_envs=2,episode_offset=93)
    right=CanonicalEvalInferenceV421(copy.deepcopy(original),num_envs=2,episode_offset=95)
    obs=torch.randn((4,6,91))
    a=whole.act(obs);b=left.act(obs[:2]);c=right.act(obs[2:])
    assert all(torch.equal(x,torch.cat([y,z])) for x,y,z in zip(a,b,c))

def test_canonical_eval_rejects_training_and_invalid_input():
    agent=TinyAgent();agent.actor.train()
    with pytest.raises(ValueError,match='eval'):CanonicalEvalInferenceV421(agent,num_envs=1)
    proxy=CanonicalEvalInferenceV421(TinyAgent(),num_envs=1)
    with pytest.raises(ValueError,match='twice'):CanonicalEvalInferenceV421(proxy.agent,num_envs=1)
    with pytest.raises(ValueError,match='evaluation-only'):proxy.act(torch.zeros((1,6,91)),explore=True)
    with pytest.raises(ValueError,match='shape/dtype'):proxy.act(torch.zeros((2,6,91)))
    with pytest.raises(ValueError,match='layout'):CanonicalEvalInferenceV421(TinyAgent(),num_envs=4001)

def test_energy_accumulator_preserves_the_exact_fp32_step_values_over_1000_ticks():
    values=new_energy_totals(1,'cpu');x=torch.tensor([1091.123046875],dtype=torch.float32)
    old=torch.zeros_like(x)
    for _ in range(1000):
        old.add_(x)
        for total in values.values():total.add_(x)
    reference=math.fsum([float(x[0])]*1000)
    assert abs(float(old[0])-reference)>.001
    assert set(values)==ENERGY_KEYS
    assert all(v.dtype==torch.float64 and float(v[0])==reference for v in values.values())
    assert x.dtype==torch.float32


def test_precise_probe_rejects_missing_measurements_instead_of_reporting_zero(monkeypatch):
    from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
    probe=object.__new__(PreciseEnergyEvalProbeV421);probe.n=1;probe.device=torch.device('cpu')
    info={key[4:]:torch.ones(1) for key in ENERGY_KEYS}
    out=(None,None,None,None,None,info)
    monkeypatch.setattr(V419EvalProbe,'_step',lambda self,*a,**k:out)
    assert probe._step() is out
    info.pop('energy_j')
    with pytest.raises(RuntimeError,match='energy measurement'):probe._step()
