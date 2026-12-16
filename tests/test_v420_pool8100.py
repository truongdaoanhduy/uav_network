"""Protect cohort boundaries, padding exclusion and canonical actor semantics."""
from pathlib import Path
import importlib

import pytest
import torch


def module(name):
    return importlib.import_module('scripts.eval_pool8100.'+name)


@pytest.mark.parametrize('count,gpus,want',[
    (1,1,[(0,0,0,1)]),(81,1,[(0,0,0,81)]),
    (82,2,[(0,0,0,81),(0,1,81,1)]),
    (163,2,[(0,0,0,81),(0,1,81,81),(1,0,162,1)]),
    (244,3,[(0,0,0,81),(0,1,81,81),(0,2,162,81),(1,0,243,1)]),
])
def test_schedule_never_drops_duplicates_or_shuffles_checkpoints(count,gpus,want):
    plan=module('schedule').plan_assignments(count,list(range(gpus)))
    assert [(p.wave,p.gpu,p.first_checkpoint,p.checkpoint_count) for p in plan]==want
    assert all(p.allocated_envs==8100 and p.episodes_per_checkpoint==100 for p in plan)
    assert [(p.env_range(0)) for p in plan]==[(1,100)]*len(plan)
    assert plan[0].env_range(plan[0].checkpoint_count-1)[1]==min(count,81)*100


@pytest.mark.parametrize('devices', [[],[0,0],[-1],[True]])
def test_invalid_gpu_topology_rejected(devices):
    with pytest.raises(ValueError):module('schedule').plan_assignments(82,devices)


@pytest.mark.parametrize('algo',['matd3','masac'])
@pytest.mark.parametrize('shared',[True,False])
def test_batched_actions_match_different_canonical_checkpoint_actors(algo,shared):
    from baselines_clean.unified_e2e_agents_v414 import build_agent
    def agent(seed):
        return build_agent(algo=algo,share_param=shared,num_agents=6,
            obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device('cpu'),
            seed=seed,num_envs=2,xy_geometry='radial_disk',tau=.01)
    agents=[agent(44),agent(45)]
    obs=torch.rand(4,6,91)
    obs[...,9]=1
    # Exercise dead agents and valid-route masking in the canonical adapter.
    obs[1,2,9]=0
    obs[3,4,9]=0
    expected=[a.act(o,explore=False) for a,o in zip(agents,obs.chunk(2))]
    pooled=agent(44)
    module('actors').install_batched_actors(pooled,[a.actor.state_dict() for a in agents],2)
    got=pooled.act(obs,explore=False)
    torch.testing.assert_close(got[0],torch.cat([a[0] for a in expected]),atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(got[1],torch.cat([a[1] for a in expected]),atol=0,rtol=0)


def test_cohort_reducer_excludes_padding_and_keeps_world_identity():
    reducer=module('worker').cohort_records
    rows=[dict(world_id=i,eval_case_id=i) for i in range(300)]
    first=reducer(rows,0,100)
    second=reducer(rows,1,100)
    assert len(first)==len(second)==100
    assert second[0]==dict(world_id=0,pool_world_id=100,eval_case_id=0)
    assert second[-1]['pool_world_id']==199
    assert max(r['pool_world_id'] for r in first+second)==199
