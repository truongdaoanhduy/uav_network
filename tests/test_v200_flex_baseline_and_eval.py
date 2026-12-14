"""V200 opt-in budget tests: no algorithm changes, correct post-training metadata."""
from __future__ import annotations
import json
import math
from pathlib import Path
import pytest
import torch
from scripts.gpu.v176_deferred_launch import parse_args,plan
from scripts.gpu.v200_flexible_config import validate_budget,actor_snapshot_count_bound
from scripts.gpu.v176_actor_bank import ActorBank
from scripts.gpu.v176_deferred_eval import CORE_EVAL_METRICS
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3,CanonicalContinuousMASAC
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC
from uav_network.algorithms.configuration.loader import load_learner_config
ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'
BASE=['--algorithm','matd3','--gpu-mode','single','--v196-fast-t4-profile',
      '--v197-vast-1gpu','--v196-batched-critics','--v199-independent-bmm',
      '--replay-backend','cuda_compact_fp16']


def _config():
    c=load_learner_config(CFG)
    c.matd3.hidden_sizes=[16,16];c.masac.hidden_sizes=[16,16]
    return c




@pytest.mark.parametrize('envs,batch,u,episodes,r,expected',[
    (1024,2048,4,11000,1024000,1000),
    (2048,2048,4,20000,1024000,500),
    (512,1024,2,20000,524288,1024),
])
def test_budget_and_transition_count(envs,batch,u,episodes,r,expected):
    x=validate_budget(envs=envs,batch_size=batch,updates_per_step=u,episodes=episodes,
        replay_capacity=r,learning_starts=131072,snapshot_stride=500)
    assert x['replay_vector_steps']==expected
    assert math.isclose(x['samples_per_transition'],batch*u/envs)
    assert math.isclose(x['updates_per_transition'],u/envs)
    assert x['replay_horizon_fraction']==round(expected/1000,4)
    assert actor_snapshot_count_bound(20000,500)==43




@pytest.mark.parametrize('reference,optimized',[
    (CanonicalContinuousMATD3,IndependentBMMMATD3),
    (CanonicalContinuousMASAC,IndependentBMMMASAC)])
def test_bmm_batch_action_matches_original_ref_even_when_uavs_die(reference,optimized):
    torch.manual_seed(216)
    c=_config();a=reference(c,21,126,'cpu');b=optimized(c,21,126,'cpu')
    b.actors.load_state_dict(a.actors.state_dict())
    obs=torch.randn(15,6,21)*.1
    obs[:,:,9]=1.;obs[2,4,9]=0.;obs[11,0,9]=0.
    for deterministic in (True,False):
        torch.manual_seed(121)
        r1=a.act_batch(obs,deterministic=deterministic,return_tensors=True)
        torch.manual_seed(121)
        r2=b.act_batch(obs,deterministic=deterministic,return_tensors=True)
        torch.testing.assert_close(r1.continuous,r2.continuous,rtol=3e-5,atol=2e-6)
        torch.testing.assert_close(r1.destination,r2.destination,rtol=0,atol=0)
        assert not r2.continuous[2,4].abs().any()
    out=b.act_batch(obs,deterministic=True,return_tensors=False)
    assert out.continuous.shape==(15,6,2)
    assert out.destination.shape==(15,6)




def test_agent_id_and_gradient_clip_confounder_are_separate_questions():
    from scripts.gpu.v192_shared_actor import SharedActorMATD3
    obj=SharedActorMATD3(_config(),21,126,'cpu')
    obs=torch.zeros(2,6,21);obs[:,:,9]=1.
    x=obj.act_batch(obs,deterministic=True,return_tensors=True).continuous
    torch.testing.assert_close(x[:,0],x[:,1],rtol=0,atol=0)
    c=_config();c.matd3.grad_clip_norm=0.1
    for cls in (CanonicalContinuousMATD3,SharedActorMATD3,IndependentBMMMATD3):
        with pytest.raises(ValueError,match='grad_clip_norm'):
            cls(c,21,126,'cpu')


@pytest.mark.parametrize('legacy,new',[
    ('SharedActorMATD3','SharedActorBMMVanillaMATD3'),
    ('SharedActorMASAC','SharedActorBMMVanillaMASAC'),
])
def test_shared_v200_update_exactly_matches_v192_original_losses_and_weights(legacy,new):
    """Paired RNG and dead-UAV observations challenge old V196 alive-mask confound."""
    from scripts.gpu import v192_shared_actor as old
    from scripts.gpu import v200_shared_bmm_vanilla as modern
    from tests.test_v192_parameter_sharing import batch
    torch.manual_seed(71)
    c=_config();a=getattr(old,legacy)(c,553,3318,'cpu')
    b=getattr(modern,new)(c,553,3318,'cpu')
    b.actors[0].load_state_dict(a.actors[0].state_dict())
    groups=('critics_q1','critics_q2','target_q1','target_q2')
    if legacy=='SharedActorMATD3':groups=('target_actors',*groups)
    for k in groups:
        getattr(b,k).load_state_dict(getattr(a,k).state_dict())
    if legacy=='SharedActorMASAC':
        with torch.no_grad():b.log_alpha.copy_(a.log_alpha)
    samples=batch(3)
    samples['observation'][0,0,9]=0.0
    samples['observation'][1,3,9]=0.0
    samples['next_observation'][0,4,9]=0.0
    for step in (1,2):
        torch.manual_seed(120+step)
        ra=a.update(samples)
        torch.manual_seed(120+step)
        rb=b.update(samples)
        assert set(ra)==set(rb),(ra,rb)
        for key in ra:
            assert math.isclose(ra[key],rb[key],rel_tol=1e-4,abs_tol=1e-5),(key,ra[key],rb[key])
        for part in ('actors','critics_q1','critics_q2','target_q1','target_q2'):
            for pa,pb in zip(getattr(a,part).parameters(),getattr(b,part).parameters()):
                torch.testing.assert_close(pa,pb,rtol=1e-4,atol=3e-5)
        if hasattr(a,'log_alpha'):
            torch.testing.assert_close(a.log_alpha,b.log_alpha,atol=1e-5,rtol=1e-4)








def test_dual_kaggle_launcher_places_learner_and_replay_on_second_card(tmp_path,monkeypatch):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args
    flags=['--algorithm','masac','--gpu-mode','dual','--v196-fast-t4-profile',
        '--v200-flex-baseline','--v200-replay-capacity','1024000',
        '--v196-batched-critics','--v199-independent-bmm',
        '--replay-backend','cuda_compact_fp16','--envs','1024','--batch-size','2048',
        '--v200-updates-per-step','4','--episodes','11000','--v200-snapshot-stride','500']
    a=parse_args(flags)
    assert a.world_device=='cuda:0' and a.learner_device=='cuda:1'
    cmd=plan(a,'masac',tmp_path/'kaggle_dry','trial')['training_command']
    assert cmd[cmd.index('--learner-device')+1]=='cuda:1'
    monkeypatch.setattr('sys.argv',['run_v151_episode_rollout.py',*cmd[2:]])
    worker=parse_and_validate_args(ROOT,'dual worker')
    assert worker.learner_device=='cuda:1' and worker.envs==1024
    with pytest.raises(SystemExit):parse_args(flags+['--learner-device','cuda:0'])
