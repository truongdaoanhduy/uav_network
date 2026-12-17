"""A selected scientific contact rule must travel with policy weights and evaluation."""
from pathlib import Path
import pytest
import torch
from baselines_clean.v419_actor_bank import V419ActorBank
from baselines_clean.unified_e2e_train_eval_2xt4 import build_parser
from baselines_clean.unified_e2e_common_v414 import _checkpoint_config

def bank(path,rule,resume=None):
    return V419ActorBank(path,algo='matd3',seed=44,train_envs=2,stride=150,
        horizon=3,obs_dim=91,cont_dim=5,disc_dim=8,tau=.01,xy_geometry='radial_disk',
        share_param=True,source_digest='paired-source',contact_rule=rule,resume_step=resume)

def test_primary_cli_and_full_resume_contract_carry_selected_contact_rule():
    args=build_parser().parse_args(['--contact-rule','v421_closed'])
    assert _checkpoint_config(args,44)['contact_rule']=='v421_closed'

def test_actor_bank_rejects_cross_contact_resume(tmp_path):
    b=bank(tmp_path/'bank','v421_closed')
    assert b.manifest['contact_rule']=='v421_closed'
    with pytest.raises(ValueError,match='contact'):
        bank(tmp_path/'bank','v420',resume=0)

def test_real_cpu_deferred_evaluation_uses_bank_contact_rule(tmp_path,monkeypatch):
    from baselines_clean.unified_e2e_agents_v414 import build_agent
    import baselines_clean.runtime_guards_v421 as factory
    from scripts.v419_deferred_val100_test1000 import _eval_snapshot
    model=build_agent('matd3',True,6,91,5,8,torch.device('cpu'),44,num_envs=2,tau=.01)
    b=bank(tmp_path/'bank','v421_closed')
    b.capture(model,step=0,updates=0,completed_episodes=0,final=True)
    calls=[]
    original=factory.make_env_v421
    def watched(**kwargs):
        e=original(**kwargs)
        calls.append((kwargs.get('contact_rule'),hasattr(e.world,'_closed_contact_rule_v421')))
        return e
    monkeypatch.setattr(factory,'make_env_v421',watched)
    row=_eval_snapshot(bank=b.manifest,bank_dir=b.root,snapshot=b.manifest['snapshots'][0],
        eval_episodes=2,batch_envs=2,base_seed=1000000044,device='cpu')
    assert calls and all(rule=='v421_closed' and attached for rule,attached in calls)
    assert row['contact_rule']=='v421_closed'
    state=torch.load(b.root/b.manifest['snapshots'][0]['file'],weights_only=True)
    state['contact_rule']='v420'
    torch.save(state,b.root/b.manifest['snapshots'][0]['file'])
    calls.clear()
    with pytest.raises(ValueError,match='contact'):
        _eval_snapshot(bank=b.manifest,bank_dir=b.root,snapshot=b.manifest['snapshots'][0],
            eval_episodes=2,batch_envs=2,base_seed=1000000044,device='cpu')
    assert not calls

def test_closed_contact_host_snapshot_restores_only_into_same_rule():
    from baselines_clean.runtime_guards_v421 import make_env_v421
    from scripts.eval_pool4000.bank_transfer_v421 import capture_bank_snapshot,restore_bank_snapshot
    def make(n,rule):
        return make_env_v421(contact_rule=rule,use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,
            disc_dim=8,horizon=3,device=torch.device('cpu'),seed=44,reward_mode='auto',
            strict_host_checks=False)
    source=make(2,'v421_closed');source.reset(seed=44)
    snapshot=capture_bank_snapshot(source,identity=None)
    matching=make(4,'v421_closed')
    restore_bank_snapshot(matching,snapshot)
    assert (matching.wp.to_torch(matching.world.buffers['v421_contact_mode'])==1).all()
    legacy=make(4,'v420')
    with pytest.raises(ValueError,match='ABI|contract'):
        restore_bank_snapshot(legacy,snapshot)


def test_existing_validation_cannot_be_relabeled_with_new_contact_rule(tmp_path):
    import json
    from tests.test_v419_wandb_three_sections import _fixture_run
    from scripts.v419_deferred_val100_test1000 import _read_completed_validation
    root=_fixture_run(tmp_path)
    manifest=json.loads((root/'actor_bank/manifest.json').read_text())
    manifest['contact_rule']='v421_closed'
    with pytest.raises(ValueError,match='contact'):
        _read_completed_validation(root/'deferred_val100_test1000/validation_snapshots.jsonl',manifest)
