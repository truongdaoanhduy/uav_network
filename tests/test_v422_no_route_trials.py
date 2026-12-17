"""Run a real tiny CPU comparison from one checkpoint on exactly paired maps."""
from dataclasses import asdict
import json
from pathlib import Path
import pytest


def test_config_rejects_unknown_or_uncontrolled_scientific_options(tmp_path):
    from baselines_clean.no_route_config_v422 import NoRouteStudyConfigV422
    for change in ({'horizon':True},{'episodes':0},{'contact_rule':'v420'},{'seed_base':44}):
        with pytest.raises(ValueError):NoRouteStudyConfigV422(**change)
    p=tmp_path/'bad.yaml';p.write_text('typo: true\n')
    with pytest.raises(ValueError):NoRouteStudyConfigV422.from_yaml(p)


def test_actual_cpu_policies_share_case_identity_and_record_version(tmp_path):
    import torch
    from baselines_clean.pre_tanh_reduction_v421 import PreTanhReductionMATD3V421
    from baselines_clean.no_route_config_v422 import NoRouteStudyConfigV422
    from scripts.experiments.v422_no_route_trials import run_case
    torch.manual_seed(44)
    a=PreTanhReductionMATD3V421(num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,
        hidden_dims=(256,256),hidden_norm='none',pre_tanh_reduction='agent_mean',
        experiment_version='V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1',device='cpu',
        xy_geometry='radial_disk',tau=.01,pre_tanh_reg=.001,p_min_w=.025,p_max_w=.1,power_cap_w=.1)
    p=tmp_path/'learner.pt';a.save(p)
    cfg=NoRouteStudyConfigV422(horizon=4,episodes=2)
    x=run_case(p,tmp_path/'legacy',cfg,'legacy_v421','cpu')
    y=run_case(p,tmp_path/'candidate',cfg,'v422_no_route','cpu')
    assert x['actor_checkpoint_sha256']==y['actor_checkpoint_sha256']
    assert x['case_identity']==y['case_identity']
    assert len(x['case_identity']['case_seeds'])==2
    for d in (x,y):
        assert d['oracle']['eval_overflow']==0
        assert len(d['metrics']['episode_records'])==2
        assert d['test1000_performed'] is False
    assert y['network_contract']['version']=='V422_NO_ROUTE_BACKOFF_1'
    assert x['network_contract']['version']=='V421_LOCKED_NETWORK'


def test_result_hash_describes_the_loaded_checkpoint_when_input_changes(monkeypatch,tmp_path):
    import hashlib,torch
    from baselines_clean.pre_tanh_reduction_v421 import PreTanhReductionMATD3V421
    from baselines_clean.no_route_config_v422 import NoRouteStudyConfigV422
    from scripts.experiments.v422_no_route_trials import run_case
    from baselines_clean import unified_e2e_evaluation_v414 as evaluation
    torch.manual_seed(44)
    agent=PreTanhReductionMATD3V421(num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,
        hidden_dims=(256,256),hidden_norm='none',pre_tanh_reduction='agent_mean',
        experiment_version='V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1',device='cpu',
        xy_geometry='radial_disk',tau=.01,pre_tanh_reg=.001,p_min_w=.025,p_max_w=.1,power_cap_w=.1)
    checkpoint=tmp_path/'live.pt';agent.save(checkpoint)
    expected=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    original=evaluation.evaluate_vectorized
    def changing_input(*args,**kwargs):
        result=original(*args,**kwargs)
        checkpoint.write_bytes(b'new checkpoint published during rollout')
        return result
    monkeypatch.setattr(evaluation,'evaluate_vectorized',changing_input)
    result=run_case(checkpoint,tmp_path/'case',NoRouteStudyConfigV422(horizon=2,episodes=1),
                    'legacy_v421','cpu')
    assert result['actor_checkpoint_sha256']==expected
