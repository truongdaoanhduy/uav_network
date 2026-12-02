"""V214 test oracles: read-only critic-action probe must not train or change RNG."""
from __future__ import annotations
import torch
from torch import nn
from scripts.gpu.v214_readonly_probe import critic_action_probe, shield_runtime_probe


class FakeLearner:
    def __init__(self,algorithm="matd3"):
        torch.manual_seed(4)
        self.device=torch.device("cpu")
        self.num_uavs=2
        self.obs_dim=3
        self.state_dim=6
        self.algorithm=algorithm
        self.updates=7
        dims=4 if algorithm=="masac" else 2
        self.actors=nn.ModuleList([nn.Linear(3,dims) for _ in range(2)])
        self.critics_q1=nn.ModuleList([nn.Linear(10,1) for _ in range(2)])
        self.critics_q2=nn.ModuleList([nn.Linear(10,1) for _ in range(2)])


def batch():
    return {"observation":torch.rand(12,2,3),
            "state":torch.rand(12,6),
            "continuous":torch.rand(12,2,2).mul(2).sub(1)}


def test_no_parameters_or_grads_or_rng_change():
    m=FakeLearner()
    b=batch()
    before=[p.detach().clone() for v in (m.actors,m.critics_q1,m.critics_q2) for p in v.parameters()]
    rng=torch.random.get_rng_state().clone()
    r=critic_action_probe(m,b,n_samples=12)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert r["updates"]==7 and len(r["agents"])==2
    assert r["n_samples"]==12
    assert 0<=r["disk_clip_fraction_actor"]<=1
    assert r["dq1_da_abs_mean"]>0
    for old,p in zip(before,(p for v in (m.actors,m.critics_q1,m.critics_q2) for p in v.parameters())):
        assert p.grad is None
        assert torch.equal(old,p.detach())


def test_masac_deterministic_mean_diagnostic_supported():
    m=FakeLearner("masac")
    r=critic_action_probe(m,batch())
    assert r["algorithm"]=="masac"
    assert len(r["agents"])==2


def test_precise_layer_separation():
    a=torch.tensor([[[1.0,1.0],[0.2,0.2]]],dtype=torch.float32)
    cand=torch.tensor([[[5.0,0.0],[0.0,0.0]]],dtype=torch.float32)
    safe=torch.tensor([[[5.0,0.0],[0.0,0.0]]],dtype=torch.float32)
    got=shield_runtime_probe(a,cand,safe,torch.tensor([0.5]),15.)
    assert got["unit_disk_clip_fraction"]==0.5
    assert got["shield_intervention_fraction_1e3"]==0.0
    assert got["shield_correction_l2_over_vmax"]==0.0
    assert got["world_reward_mean"]==0.5
    safe[0,0,0]=2
    got2=shield_runtime_probe(a,cand,safe,torch.tensor([-0.4]),15.)
    assert got2["shield_intervention_fraction_1e3"]==0.5
    assert got2["shield_correction_sq_sum_per_env"]>0


def test_reject_wrong_shapes():
    m=FakeLearner()
    b=batch();b["continuous"]=torch.zeros(12,2,3)
    try:
        critic_action_probe(m,b)
    except ValueError:
        return
    raise AssertionError("Shape guard did not reject invalid dimension")
