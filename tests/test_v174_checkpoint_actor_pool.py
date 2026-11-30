"""Unpaired 4096-world checkpoint pool: source actor deterministic parity tests."""
from __future__ import annotations
import json
from pathlib import Path
import pytest
import torch

from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3,CanonicalContinuousMASAC,
)
from scripts.gpu.v174_checkpoint_pool_eval import (
    ActorOnlyCheckpoint,policy_actions,build_assignment_mask,
)

ROOT=Path(__file__).resolve().parents[1]
LEARNER=ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'


@pytest.mark.parametrize('algorithm,canonical_cls',[
    ('matd3',CanonicalContinuousMATD3),
    ('masac',CanonicalContinuousMASAC),
])
def test_actor_only_checkpoint_same_deterministic_actions_as_canonical(tmp_path,algorithm,canonical_cls):
    torch.manual_seed(44)
    original=canonical_cls(load_learner_config(LEARNER),553,3318,device='cpu')
    path=tmp_path/(algorithm+'.pt')
    original.save(path)
    light=ActorOnlyCheckpoint.load(path,algorithm,'cpu')
    obs=torch.randn((3,6,553),dtype=torch.float32)
    obs[...,9]=torch.tensor([1.,0.,1.])[:,None]
    obs[...,10]=1
    obs[...,-3:]=torch.tensor([0.,1.,0.])
    expected=original.act_batch(obs,deterministic=True,return_tensors=True)
    actual=policy_actions(light,obs)
    assert torch.equal(expected.continuous,actual),(
        algorithm,(expected.continuous-actual).abs().max())
    assert light.num_uavs==6 and light.obs_dim==553 and light.state_dim==3318


def test_actor_only_loader_rejects_mixed_algo(tmp_path):
    original=CanonicalContinuousMATD3(load_learner_config(LEARNER),553,3318,'cpu')
    p=tmp_path/'one.pt'
    original.save(p)
    with pytest.raises(ValueError,match='format|algorithm'):
        ActorOnlyCheckpoint.load(p,'masac','cpu')


def test_assignment_mask_must_not_include_unassigned_tail():
    from scripts.gpu.v174_checkpoint_pool import plan_waves
    groups=plan_waves([Path('a.pt'),Path('b.pt')],capacity=4096,group_size=100)[0]
    mask=build_assignment_mask(groups,capacity=4096)
    assert mask.dtype==torch.bool and mask.shape==(4096,)
    assert mask[:200].all() and not mask[200:].any()
    assert int(mask.sum())==200


def test_pool_pure_plan_does_not_mislabel_disjoint_cohorts_as_paired():
    from scripts.gpu.v174_checkpoint_pool import plan_waves,plan_as_json
    v=plan_as_json(plan_waves([Path('c1.pt'),Path('c2.pt')]))
    assert v[0]['groups'][0]['env_start_1based']==1
    assert v[0]['groups'][1]['env_start_1based']==101
    assert not any(g['paired_scenario_comparison'] for g in v[0]['groups'])
