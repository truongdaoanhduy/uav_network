"""Execution layout never disguises wrong cohorts or a failed numeric budget."""
import copy
import hashlib
import pytest
from tests.test_v421_numeric_comparison import sample
from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
from baselines_clean.evaluation_seed_bank_v420 import seed_bank_id
from scripts.eval_pool4000.numeric_comparison_v421 import compare_evaluations

def cases100():
    one=sample();rows=[]
    for i in range(100):
        row=copy.deepcopy(one['metrics']['episode_records'][0])
        row.update(eval_case_id=i,eval_seed=44+i,world_id=i,map_sha256=hashlib.sha256(str(i).encode()).hexdigest())
        rows.append(row)
    one.update(requested_episodes=100,case_seeds=list(range(44,144)),
               case_map_sha256=[r['map_sha256'] for r in rows],
               seed_bank_id=seed_bank_id(44,100,1,protocol=one['seed_protocol']),
               metrics=summarize_episode_rows(rows))
    return one

def pooled():
    one=cases100();one['pool']=dict(device='cuda:0',allocated_envs=4000,slot=3,
        env_first=301,env_last=400,cohort_local_sensor_indices=True)
    for i,row in enumerate(one['metrics']['episode_records']):row['pool_world_id']=300+i
    return one

def test_energy_excess_is_reported_separately_but_still_fails():
    a=sample();b=copy.deepcopy(a)
    b['metrics']['episode_records'][0]['diagnostics']['sum_env_energy_j']+=1
    b['metrics']=summarize_episode_rows(b['metrics']['episode_records'])
    report=compare_evaluations(a,b)
    assert not report['passed'] and report['status']=='NUMERICAL_BUDGET_EXCEEDED'
    assert len(report['numeric_budget_violations'])==2
    assert not report['mission_differences']

def test_pool_execution_metadata_is_preserved_without_false_task_differences():
    a=pooled();b=cases100()
    for i,row in enumerate(b['metrics']['episode_records']):row['world_id']=i%50
    b['eval_batch_envs']=50;a['eval_batch_envs']=100
    before=copy.deepcopy(a)
    report=compare_evaluations(a,b)
    assert report['passed'] and not report['mission_differences']
    assert any(row['path']=='/pool' for row in report['execution_differences'])
    assert any(row['path'].endswith('/pool_world_id') for row in report['execution_differences'])
    assert any(row['path'].endswith('/world_id') for row in report['execution_differences'])
    assert a==before

@pytest.mark.parametrize('fault',['slot','capacity','world','orphan','null'])
def test_corrupt_pool_metadata_is_never_accepted_as_execution_only(fault):
    a=pooled();b=cases100()
    if fault=='slot':a['pool']['slot']=40
    elif fault=='capacity':a['pool']['allocated_envs']=100
    elif fault=='world':a['metrics']['episode_records'][0]['pool_world_id']=0
    elif fault=='orphan':del a['pool']
    else:a['pool']=None
    assert not compare_evaluations(a,b)['passed']

def test_true_mission_difference_remains_an_exact_failure():
    a=sample();b=copy.deepcopy(a)
    b['metrics']['episode_records'][0]['gcs_true_targets']=11.
    b['metrics']=summarize_episode_rows(b['metrics']['episode_records'])
    r=compare_evaluations(a,b)
    assert not r['passed'] and r['mission_differences'] and not r['numeric_budget_violations']


@pytest.mark.parametrize('broken',[{},None,{'metrics':{}}])
def test_invalid_payload_still_produces_a_failed_report(broken):
    assert not compare_evaluations(broken,sample())['passed']


@pytest.mark.parametrize('device',['cuda:invalid','cuda:','cuda:-1','cuda:0x','cuda:0'+chr(10),'cpu:0'])
def test_invalid_cuda_device_metadata_fails(device):
    a=pooled();a['pool']['device']=device
    report=compare_evaluations(a,cases100())
    assert not report['passed']
    assert any(row['path']=='/execution_validation' for row in report['mission_differences'])


@pytest.mark.parametrize('device',['cuda:0','cuda:12'])
def test_cuda_device_ordinals_are_execution_metadata(device):
    a=pooled();a['pool']['device']=device
    assert compare_evaluations(a,cases100())['passed']
