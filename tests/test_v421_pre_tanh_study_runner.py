"""The paired runner must execute real tiny train/Val cases and record source identity."""
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('change',[
    {'num_envs':True},{'pre_tanh_reg':.006},{'contact_rule':'v420'},
    {'hidden_norm':'batchnorm'},{'train_seed':45},{'eval_episodes':0},
    {'batch_size':1000000}])
def test_study_config_rejects_uncontrolled_changes(change):
    from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421
    with pytest.raises(ValueError):PreTanhStudyConfigV421(**change)


def test_yaml_unknown_field_is_not_ignored(tmp_path):
    from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421
    path=tmp_path/'study.yaml';path.write_text('typo_reduction: team_mean\n')
    with pytest.raises(ValueError,match='Unknown'):PreTanhStudyConfigV421.from_yaml(path)


def test_cpu_paired_study_records_same_cases_and_distinct_formula_contracts(tmp_path):
    import yaml
    from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421
    cfg=PreTanhStudyConfigV421(num_envs=2,batch_size=4,replay_capacity=32,
        outer_steps=8,horizon=4,eval_episodes=2,log_interval=4)
    config=tmp_path/'tiny.yaml';config.write_text(yaml.safe_dump(dataclasses.asdict(cfg)))
    root=Path(__file__).resolve().parents[1]
    output=tmp_path/'study'
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(root),str(root/'research/zhang_xue/src'),
        str(root/'baselines/matd3_masac/src')])
    command=[sys.executable,'scripts/experiments/v421_pre_tanh_reduction_trials.py',
             '--config',str(config),'--output',str(output),'--device','cpu']
    result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr+'\n'+ '\n'.join(
        p.read_text()[-6000:] for p in output.glob('*.log'))
    status=json.loads((output/'STATUS.json').read_text())
    assert status['status']=='COMPLETE' and status['paired'] and not status['heldout_used']
    data=json.loads((output/'RESULTS.json').read_text())
    a,b=data['results']
    assert a['pre_tanh_reduction']=='agent_mean' and b['pre_tanh_reduction']=='team_mean'
    assert a['config']['experiment_version']=='V421_PRE_TANH_REDUCTION_CLOSED_CONTACT_1'
    assert a['updates']==b['updates']>0
    assert a['initial_actor_linear_sha256']==b['initial_actor_linear_sha256']
    assert a['initial_observation_sha256']==b['initial_observation_sha256']
    for row in (a,b):
        assert row['validation']['case_seeds']==[1000000044,1000000045]
        assert len(set(row['validation']['case_map_sha256']))==2
        assert row['replay_boundary_capacity']==32
        assert row['test1000_performed'] is False
