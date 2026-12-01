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


def test_v200_20k_u2_r1m_stride500_and_two_approaches_same_lr():
    cases=[BASE+['--v200-flex-baseline','--v200-updates-per-step','2',
         '--v200-replay-capacity','1024000','--v200-snapshot-stride','500',
         '--episodes','20000','--envs','2048','--batch-size','1024'],
         [x for x in BASE if x not in ('--v199-independent-bmm',)] +
         ['--v200-flex-baseline','--v200-updates-per-step','2',
          '--v200-replay-capacity','1024000','--v200-snapshot-stride','500',
          '--episodes','20000','--envs','2048','--batch-size','1024','--parameter-sharing']]
    for case in cases:
        a=parse_args(case)
        x=plan(a,'matd3',Path('/tmp/v200_test'),'trial')
        cmd=x['training_command']
        for flag,val in [('--replay-capacity','1024000'),('--updates-per-step','2'),
                          ('--deferred-actor-every-vector-steps','500'),
                          ('--lr-schedule','constant'),('--envs','2048'),('--batch-size','1024')]:
            assert cmd[cmd.index(flag)+1]==val,(flag,cmd)
        assert '--v200-flex-baseline' in cmd
        assert '--v200-flex-baseline' in case
    assert '--share-actor-parameters' not in plan(parse_args(cases[0]),'matd3',Path('/tmp/v200_i'),'trial')['training_command']
    assert '--share-actor-parameters' in plan(parse_args(cases[1]),'matd3',Path('/tmp/v200_s'),'trial')['training_command']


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


def test_reject_invalid_v200_without_touching_v199_defaults():
    legacy=parse_args(BASE+['--episodes','11000'])
    assert legacy.replay_capacity==524288
    assert not legacy.v200_flex_baseline
    with pytest.raises(SystemExit):parse_args(BASE+['--episodes','20000'])
    with pytest.raises(SystemExit):parse_args(BASE+['--v200-updates-per-step','2'])
    with pytest.raises(SystemExit):parse_args(BASE+['--v200-flex-baseline',
        '--v200-replay-capacity','524287','--episodes','20000'])
    with pytest.raises(SystemExit):parse_args(BASE+['--v200-flex-baseline',
        '--v200-updates-per-step','16','--episodes','20000'])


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


def test_v200_eval_11000_and_e2048_manifest_stride500_and_immutable_test(tmp_path,monkeypatch):
    from scripts.gpu import v176_deferred_eval as flow
    obj=CanonicalContinuousMATD3(_config(),553,3318,'cpu')
    bank=ActorBank(tmp_path/'actors','matd3',500,envs=2048)
    bank.capture(obj,0,episodes=0)
    bank.capture(obj,500,episodes=11000,final=True)
    result=tmp_path/'result.json'
    job={'status':'V84_ROLLOUT_COMPLETED','algorithm':'matd3',
         'deferred_actor_snapshot_every_vector_steps':500,
         'deferred_actor_snapshots_complete':True,'deferred_actor_dir':str(bank.root),
         'world_steps':500,'envs':2048,'training_episodes_completed':11000,
         'train_episode_target':11000,'validation_history':[],
         'validation_every_episodes':0,'seed':44}
    result.write_text(json.dumps(job))
    calls=[]
    def fake_evaluate(path,algo,*,seed,episodes,**opts):
        calls.append((str(path),seed,episodes))
        z={'count':episodes,'mean':4.0,'iqm':4.0,'std':0.,'median':4.0,'min':4.0,'max':4.0}
        return {'deterministic':True,'eval_seed':seed,'completed_episodes':episodes,
                'eval_episodes_requested':episodes,'metrics':{k:dict(z) for k in CORE_EVAL_METRICS}}
    monkeypatch.setattr(flow,'evaluate_one',fake_evaluate)
    got=flow.execute(result=result,algorithm='matd3',validation_seed=100044,test_seed=200044)
    assert len(got['validation_history'])==2
    assert all(row['envs']==2048 for row in got['validation_history'])
    assert [c[2] for c in calls]==[100,100,1000]
    assert (tmp_path/'heldout_test1000.immutable.json').exists()
    result.write_text(json.dumps(job))
    got=flow.execute(result=result,algorithm='matd3',validation_seed=100044,test_seed=200044)
    assert len(calls)==3,'Test1000 must not rerun after supervisor restart'
    assert got['heldout_evaluation']['completed_episodes']==1000
    # Wrong 12k or incomplete target must fail closed.
    job['training_episodes_completed']=10000
    result.write_text(json.dumps(job))
    with pytest.raises(ValueError,match='11000 episode budget incomplete'):
        flow.execute(result=result,algorithm='matd3',validation_seed=100044,test_seed=200044)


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


def test_v200_flex_selects_unmasked_shared_not_old_v196():
    from scripts.gpu.v196_profile_setup import select_shared_actor,source_for_shared_actor
    a=parse_args([x for x in BASE if x!='--v199-independent-bmm'] +
        ['--v200-flex-baseline','--parameter-sharing','--episodes','20000'])
    a.batched_critics=a.v196_batched_critics  # Profile receives worker arguments, not launcher flags.
    assert select_shared_actor(a).__module__=='scripts.gpu.v200_shared_bmm_vanilla'
    assert source_for_shared_actor(a)=='scripts/gpu/v200_shared_bmm_vanilla.py'
    prior=parse_args([x for x in BASE if x!='--v199-independent-bmm']+
        ['--parameter-sharing','--episodes','11000'])
    prior.batched_critics=prior.v196_batched_critics
    assert select_shared_actor(prior).__module__=='scripts.gpu.v196_batched_critics'


def test_worker_uses_v200_plan_fields_for_20k_real_cli(tmp_path,monkeypatch):
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args
    a=parse_args(BASE+['--v200-flex-baseline','--v200-updates-per-step','2',
        '--v200-replay-capacity','524288','--v200-snapshot-stride','500',
        '--episodes','20000','--envs','2048','--batch-size','1024'])
    cmd=plan(a,'matd3',tmp_path/'runcase','trial')['training_command']
    monkeypatch.setattr('sys.argv',['run_v151_episode_rollout.py',*cmd[2:]])
    worker=parse_and_validate_args(ROOT,'real worker')
    assert (worker.envs,worker.batch_size,worker.updates_per_step,
        worker.episodes,worker.replay_capacity,worker.deferred_actor_every_vector_steps)==(
        2048,1024,2,20000,524288,500)
    assert worker.independent_bmm and worker.v200_flex_baseline
    assert worker.lr_schedule=='constant'


def test_offline_pilot_is_explicit_and_does_not_claim_remote_upload():
    a=parse_args(BASE+['--v200-flex-baseline','--episodes','11000','--offline-ok','--no-strict-hf'])
    assert a.offline_ok and not a.strict_hf
    info=plan(a,'matd3',Path('/tmp/v200_offline'),'trial')
    assert '--strict-hf' not in info['tracking_command']
    assert not info['remote_hf_upload_must_succeed']
    legacy=parse_args(BASE+['--episodes','11000'])
    assert legacy.strict_hf and '--strict-hf' in plan(legacy,'matd3',Path('/tmp/v199_online'),'trial')['tracking_command']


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
