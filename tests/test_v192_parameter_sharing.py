"""V192 true shared actor CTDE, snapshot fidelity and backward-compatible guards."""
from __future__ import annotations
from pathlib import Path
import copy
import math
import pytest
import torch

from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3, CanonicalContinuousMASAC
from scripts.gpu.v192_shared_actor import SharedActorMATD3, SharedActorMASAC
from scripts.gpu.v176_actor_bank import ActorBank, read_manifest
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint, policy_actions
from scripts.gpu.v177_model_metrics import model_parameter_counts
from scripts.gpu.v176_deferred_launch import parse_args,plan

CFG=Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'


def config():
    cfg=load_learner_config(CFG)
    cfg.matd3.hidden_sizes=[16,16]
    cfg.masac.hidden_sizes=[16,16]
    return cfg


def batch(bs=3):
    g=torch.Generator().manual_seed(192)
    obs=torch.randn(bs,6,553,generator=g)*0.12
    next_obs=torch.randn(bs,6,553,generator=g)*0.14
    obs[:,:,9]=1.
    next_obs[:,:,9]=1.
    return {'observation':obs,'next_observation':next_obs,
            'state':obs.reshape(bs,-1).clone(),
            'next_state':next_obs.reshape(bs,-1).clone(),
            'continuous':torch.randn(bs,6,2,generator=g).clamp(-1,1)*0.1,
            'reward':torch.tensor([1.,-0.3,0.2])[:bs],
            'terminated':torch.zeros(bs)}


@pytest.mark.parametrize('algorithm,cls,base',[
    ('matd3',SharedActorMATD3,CanonicalContinuousMATD3),
    ('masac',SharedActorMASAC,CanonicalContinuousMASAC),
])
def test_actor_tied_and_critic_independent_parameter_accounting(algorithm,cls,base):
    torch.manual_seed(44)
    shared=cls(config(),553,3318,'cpu')
    separate=base(config(),553,3318,'cpu')
    assert len(set(map(id,shared.actors)))==1
    assert len(shared.actor_opts)==1
    assert len(set(map(id,shared.critics_q1)))==6
    assert len(set(map(id,shared.critics_q2)))==6
    if algorithm=='matd3':
        assert len(set(map(id,shared.target_actors)))==1
        assert shared.target_actors[0] is not shared.actors[0]
    counts=model_parameter_counts(shared)
    old=model_parameter_counts(separate)
    assert counts['actor_unique_networks']==1
    assert counts['actor_shared_flag']==1
    assert old['actor_unique_networks']==6
    assert counts['actor_parameters_total']==old['actor_parameters_per_uav']
    assert counts['trainable_parameters_total']==old['trainable_parameters_total']-5*old['actor_parameters_per_uav']
    assert counts['total_parameters_including_targets']<old['total_parameters_including_targets']
    obs=batch(3)['observation']
    acts=shared.act_batch(obs,deterministic=True,return_tensors=True).continuous
    assert acts.shape==(3,6,2)
    all_same=obs[:,0:1,:].expand(-1,6,-1).contiguous()
    same_act=shared.act_batch(all_same,deterministic=True,return_tensors=True).continuous
    assert torch.allclose(same_act[:,0],same_act[:,5],atol=0,rtol=0)
    assert not torch.allclose(acts[:,0],acts[:,1])
    obs[:,:,9]=0.
    assert not shared.act_batch(obs,deterministic=True,return_tensors=True).continuous.any()


@pytest.mark.parametrize('algorithm,cls', [('matd3',SharedActorMATD3),('masac',SharedActorMASAC)])
def test_single_adam_step_and_real_gradients_per_shared_actor(algorithm,cls):
    torch.manual_seed(44)
    learner=cls(config(),553,3318,'cpu')
    b=batch(3)
    original=[p.detach().clone() for p in learner.actors[0].parameters()]
    report1=learner.update(b)
    assert all(math.isfinite(x) for x in report1.values())
    if algorithm=='matd3':
        assert 'actor_loss' not in report1
        assert all(torch.equal(p,old) for p,old in zip(learner.actors[0].parameters(),original))
        report2=learner.update(b)
        assert 'actor_loss' in report2
    else:
        assert 'actor_loss' in report1 and 'alpha_mean' in report1
        assert len(learner.log_alpha)==6
    assert any(not torch.equal(p,old) for p,old in zip(learner.actors[0].parameters(),original))
    steps={int(st['step']) for st in learner.actor_opts[0].state.values()}
    assert steps=={1}, 'One shared actor must receive ONE Adam optimizer step, not six'
    assert len(learner.actor_opts)==1
    assert all(not p.requires_grad for c in getattr(learner,'target_q1',[]) for p in c.parameters())


@pytest.mark.parametrize('algorithm,cls', [('matd3',SharedActorMATD3),('masac',SharedActorMASAC)])
def test_shared_full_save_load_and_actor_only_eval_match(algorithm,cls,tmp_path):
    torch.manual_seed(44)
    model=cls(config(),553,3318,'cpu')
    model.update(batch(3))
    if algorithm=='matd3':model.update(batch(3))
    saved=tmp_path/'shared.full.pt'
    model.save(saved)
    loaded=cls.load(saved,'cpu')
    assert loaded.updates==model.updates
    assert len(loaded.actor_opts)==1 and len(set(map(id,loaded.actors)))==1
    observations=batch(3)['observation']
    before=model.act_batch(observations,deterministic=True,return_tensors=True).continuous
    after=loaded.act_batch(observations,deterministic=True,return_tensors=True).continuous
    assert torch.allclose(before,after,atol=0,rtol=0)
    with pytest.raises(ValueError,match='not V192'):
        (SharedActorMASAC if algorithm=='matd3' else SharedActorMATD3).load(saved,'cpu')

    bank=ActorBank(tmp_path/'bank',algorithm,100,envs=4096)
    assert bank.capture(model,0,episodes=0)
    assert bank.capture(model,100,episodes=4096,final=True)
    manifest=read_manifest(bank.root,required_final_step=100)
    assert all(x['parameter_sharing']=='actor_all_6' for x in manifest['snapshots'])
    actor_file=bank.root/'actor_step00000100.pt'
    data=torch.load(actor_file,map_location='cpu',weights_only=True)
    assert data['format']=='v192_shared_actor_'+algorithm
    assert data['sharing']=='actor_all_6'
    assert set(data['actors'])==set(model.actors[0].state_dict())
    actor_model=ActorOnlyCheckpoint.load(actor_file,algorithm,'cpu')
    assert len(set(map(id,actor_model.actors)))==1
    actual=policy_actions(actor_model,observations)
    assert torch.allclose(actual,before,atol=0,rtol=0)
    data['sharing']='independent_6'
    forged=tmp_path/'forged.pt'
    torch.save(data,forged)
    with pytest.raises(ValueError,match='metadata'):
        ActorOnlyCheckpoint.load(forged,algorithm,'cpu')


def test_legacy_actor_bank_does_not_accidentally_share(tmp_path):
    old=CanonicalContinuousMATD3(config(),553,3318,'cpu')
    bank=ActorBank(tmp_path/'independent','matd3',100,envs=4096)
    bank.capture(old,0,episodes=0)
    bank.capture(old,100,episodes=1,final=True)
    read_manifest(bank.root,required_final_step=100)
    original=ActorOnlyCheckpoint.load(bank.root/'actor_step00000100.pt','matd3','cpu')
    assert len(set(map(id,original.actors)))==6


def test_launcher_optin_only_and_incompatible_variants_rejected(tmp_path):
    base=['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok']
    args=parse_args([*base,'--parameter-sharing'])
    assert args.parameter_sharing
    planned=plan(args,'matd3',tmp_path/'shared','smoke192')
    assert '--share-actor-parameters' in planned['training_command']
    assert planned['actor_parameter_sharing']=='actor_all_6'
    assert planned['actor_snapshot_every_vector_steps']==100
    assert planned['post_training']['validation_episodes_per_checkpoint']==100
    assert planned['post_training']['test_episodes_best_only']==1000
    old=parse_args(base)
    unshared=plan(old,'matd3',tmp_path/'unshared','smoke192old')
    assert '--share-actor-parameters' not in unshared['training_command']
    assert unshared['actor_parameter_sharing']=='independent_6'
    with pytest.raises(SystemExit):parse_args([*base,'--parameter-sharing','--v147-inactive-agent-mask'])
    with pytest.raises(SystemExit):parse_args([*base,'--parameter-sharing','--checkpoint-interval','100'])
