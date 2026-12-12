"""Resume contract tests use real optimizer state and an explicitly shared RNG."""
import copy
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32
from baselines_clean.flash_masac_dist_fp32 import FlashMASACDistFP32
from tests.test_v398_method_trials import tiny_batch


def make_agent(kind, **overrides):
    torch.manual_seed(44)
    common = dict(num_agents=2, obs_dim=12, cont_dim=4, disc_dim=2,
        share_param=False, device='cpu', num_envs=4, critic_warmup_updates=2)
    if kind in ('matd3','masac'):
        common.update(hidden_dims=(16,16), preset='q1_layernorm')
        cls = CanonicalMATD3FP32 if kind=='matd3' else CanonicalMASACFP32
    else:
        common.update(actor_hidden_dim=16, critic_hidden_dim=16,
            expansion=2, num_atoms=11, deterministic_c51=True)
        cls = FastMATD3SimbaV2FP32 if kind=='fast' else FlashMASACDistFP32
        if kind=='fast':common.update(preset='v399_stable')
    common.update(overrides)
    return cls(**common)


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_native_checkpoint_continues_all_state_with_same_external_rng(kind,tmp_path):
    original=make_agent(kind)
    batch=tiny_batch()
    original.update_normalizers(batch['obs'], batch['reward'], batch['terminated'].bool())
    torch.manual_seed(800);original.update(batch)
    path=tmp_path/'resume.pt';original.save(path)
    restored=make_agent(kind);restored.load(path)
    assert restored.update_steps==original.update_steps
    for step in range(3):
        torch.manual_seed(900+step);expected=original.update(batch)
        torch.manual_seed(900+step);actual=restored.update(batch)
        assert actual.keys()==expected.keys()
        for key in expected:assert torch.equal(expected[key],actual[key]),key
        for key,value in original.state_dict().items():
            assert torch.equal(value,restored.state_dict()[key]),key
    if kind in ('masac','flash'):
        assert original.alpha_c_opt.step_count.sum() > 0


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_native_resume_rejects_changed_warmup_before_mutation(kind,tmp_path):
    original=make_agent(kind);original.update(tiny_batch())
    path=tmp_path/'resume.pt';original.save(path)
    candidate=make_agent(kind,critic_warmup_updates=99)
    before=copy.deepcopy(candidate.state_dict())
    with pytest.raises(ValueError,match='critic_warmup_updates'):
        candidate.load(path)
    for key,value in before.items():assert torch.equal(value,candidate.state_dict()[key]),key


@pytest.mark.parametrize('kind,change',[
    ('matd3',dict(pre_tanh_deadzone_tau=3.)),
    ('fast',dict(actor_head_bound_max=0.)),
    ('flash',dict(deterministic_c51=False)),
])
def test_native_resume_rejects_changed_stabilizer(kind,change,tmp_path):
    original=make_agent(kind);original.update(tiny_batch())
    path=tmp_path/'resume.pt';original.save(path)
    with pytest.raises(ValueError,match=next(iter(change))):make_agent(kind,**change).load(path)


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_actor_snapshot_rejects_changed_action_semantics_before_mutation(kind):
    original=make_agent(kind,power_cap_w=.5)
    with torch.no_grad():next(original.actor.parameters()).add_(.123)
    candidate=make_agent(kind,power_cap_w=.1)
    before=copy.deepcopy(candidate.state_dict())
    with pytest.raises(ValueError,match='power_cap_w'):
        candidate.load_actor_state_dict(original.actor_state_dict_cpu())
    for key,value in before.items():assert torch.equal(value,candidate.state_dict()[key]),key


def test_actor_snapshot_rejects_parameterless_feature_norm_change():
    original=make_agent('matd3',actor_feature_norm=True)
    candidate=make_agent('matd3',actor_feature_norm=False)
    with pytest.raises(ValueError,match='actor_feature_norm'):
        candidate.load_actor_state_dict(original.actor_state_dict_cpu())


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_actor_snapshot_same_configuration_preserves_deterministic_action(kind):
    original=make_agent(kind)
    batch=tiny_batch()
    original.update_normalizers(batch['obs'],torch.ones(4),torch.zeros(4,dtype=torch.bool))
    candidate=make_agent(kind);candidate.load_actor_state_dict(original.actor_state_dict_cpu())
    expected=original.act(batch['obs'],explore=False)
    actual=candidate.act(batch['obs'],explore=False)
    for x,y in zip(expected,actual):assert torch.equal(x,y)


@pytest.mark.parametrize('kind',['matd3','masac','fast','flash'])
def test_actor_snapshot_requires_observation_statistics_before_mutation(kind):
    original=make_agent(kind);snapshot=original.actor_state_dict_cpu();snapshot.pop('obs_norm')
    candidate=make_agent(kind);before=copy.deepcopy(candidate.state_dict())
    with pytest.raises(ValueError,match='obs_norm'):
        candidate.load_actor_state_dict(snapshot)
    for key,value in before.items():assert torch.equal(value,candidate.state_dict()[key])


def test_full_checkpoint_validates_resolved_agent_config(tmp_path):
    from dataclasses import asdict
    from baselines_clean import unified_e2e_train_eval_2xt4 as runner
    args=runner.build_parser().parse_args(['--algo','matd3','--device','cpu'])
    agent=make_agent('matd3');before=copy.deepcopy(agent.state_dict())
    saved=asdict(agent.cfg);saved['critic_warmup_updates']=99
    path=tmp_path/'bad_full.pt'
    torch.save(dict(schema=runner.FULL_CKPT_SCHEMA,algo=args.algo,
        experiment_contract=runner._checkpoint_config(args,args.seed),
        baseline_source_sha256=runner._baseline_source_digest(),
        agent_state=dict(config=saved,model_state_dict=before,
            actor_opt=agent.actor_opt.state_dict(),critic_opt=agent.critic_opt.state_dict(),update_steps=0)),path)
    with pytest.raises(ValueError,match='critic_warmup_updates'):
        runner.load_full_checkpoint(path,args=args,agent=agent,replay=None,env=None,device=torch.device('cpu'))
    for key,value in before.items():assert torch.equal(value,agent.state_dict()[key])


def test_full_checkpoint_rejects_experimental_trial_before_writing(tmp_path):
    from audit.v398_method_trials.methods import build_trial,TrialSpec
    from baselines_clean import unified_e2e_train_eval_2xt4 as runner
    agent=build_trial(TrialSpec(),num_agents=2,obs_dim=12,disc_dim=2,small_test=True)
    path=tmp_path/'trial.pt'
    with pytest.raises(RuntimeError,match='trial'):
        runner.save_full_checkpoint(path,args=None,agent=agent,replay=None,env=None,
            obs=None,step=0,total_updates=0,seed=44,device=torch.device('cpu'),
            last_eval=None,best_eval_return=0.)
    assert not path.exists()


@pytest.mark.parametrize('mode',['native_weights','actor_snapshot'])
def test_uncapped_weights_cannot_silently_bypass_requested_head_cap(mode,tmp_path):
    source=make_agent('fast',actor_head_bound_max=0.)
    with torch.no_grad():source.actor.head.bias[:,:,:source.cfg.cont_dim].fill_(10.)
    bound=source.actor.head.weight[:,:,:source.cfg.cont_dim].norm(dim=1)
    bound=bound+source.actor.head.bias[:,0,:source.cfg.cont_dim].abs()
    assert bound.max()>2.5
    candidate=make_agent('fast',actor_head_bound_max=2.5)
    before=copy.deepcopy(candidate.state_dict())
    if mode=='native_weights':
        path=tmp_path/'uncapped.pt';source.save(path)
        load=lambda:candidate.load(path,load_optimizers=False)
    else:
        snapshot=source.actor_state_dict_cpu()
        load=lambda:candidate.load_actor_state_dict(snapshot)
    with pytest.raises(ValueError,match='actor_head_bound_max'):load()
    for key,value in before.items():assert torch.equal(value,candidate.state_dict()[key]),key


@pytest.mark.parametrize('change',[
    {'actor_feature_norm': True}, {'pre_tanh_l2_weight': .1},
])
def test_missing_legacy_optional_keys_keep_their_original_meaning(change,tmp_path):
    # These two missing keys meant False/0.0 in V398, never the candidate's
    # requested defaults. The historical success case is in the V396 suite.
    source=make_agent('matd3',preset='vanilla')
    path=tmp_path/'legacy_optional.pt';source.save(path)
    checkpoint=torch.load(path,weights_only=False)
    checkpoint['config'].pop('actor_feature_norm')
    checkpoint['config'].pop('pre_tanh_l2_weight')
    torch.save(checkpoint,path)
    candidate=make_agent('matd3',preset='vanilla',**change)
    before=copy.deepcopy(candidate.state_dict())
    with pytest.raises(ValueError,match=next(iter(change))):candidate.load(path)
    for key,value in before.items():assert torch.equal(value,candidate.state_dict()[key]),key
