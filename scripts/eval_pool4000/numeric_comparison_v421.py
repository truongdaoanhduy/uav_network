"""Strict comparison v2: separate numeric budget, task identity and execution."""
import copy
import re
from baselines_clean.eval_numeric_comparison_v421 import compare_evaluations as strict_compare
from baselines_clean.eval_numeric_comparison_v421 import ENERGY_FIELDS,required_diagnostics
from scripts.eval_pool4000.schedule import POOL_ENVS

VERSION='V421_FAST_FP32_COMPARISON_2'
ROW_EXECUTION=('world_id','eval_chunk_seed','pool_world_id')

def _normalized(item):
    value=copy.deepcopy(item)
    rows=value.get('metrics',{}).get('episode_records',[])
    pool=value.get('pool')
    if 'pool' in value and pool is None:raise ValueError('Invalid null pool metadata')
    if pool is not None:
        if (not isinstance(pool,dict) or value.get('requested_episodes')!=100
                or type(pool.get('slot')) is not int or not 0<=pool['slot']<POOL_ENVS//100
                or type(pool.get('allocated_envs')) is not int or pool['allocated_envs']!=POOL_ENVS):
            raise ValueError('Invalid pool execution metadata')
        slot=pool['slot']
        if (pool.get('env_first')!=slot*100+1 or pool.get('env_last')!=(slot+1)*100
                or pool.get('cohort_local_sensor_indices') is not True
                or not isinstance(pool.get('device'),str) or re.fullmatch(r'cuda:[0-9]+',pool['device']) is None):
            raise ValueError('Invalid pool cohort bounds/device')
        if [row.get('pool_world_id') for row in rows]!=list(range(slot*100,(slot+1)*100)):
            raise ValueError('Mixed/missing pool cohort world IDs')
        value.pop('pool')
    elif any('pool_world_id' in row for row in rows):
        raise ValueError('Orphan pool cohort world IDs')
    for row in rows:
        if type(row.get('world_id')) is not int or row['world_id']<0:
            raise ValueError('Invalid execution world ID')
        if 'eval_chunk_seed' in row and (type(row['eval_chunk_seed']) is not int or row['eval_chunk_seed']<0):
            raise ValueError('Invalid execution chunk seed')
        row.pop('pool_world_id',None)
    return value

def compare_evaluations(left,right):
    error=None
    try:
        a,b=_normalized(left),_normalized(right)
    except (ValueError,TypeError,AttributeError,KeyError) as problem:
        a,b=left,right;error=str(problem)
    report=strict_compare(a,b)
    report['source_comparator_version']=report['version'];report['version']=VERSION
    report['numeric_budget_violations']=[]
    semantic=[]
    for row in report['mission_differences']:
        if row.get('reason')=='energy error exceeds measured budget' and row['path'].rsplit('/',1)[-1] in ENERGY_FIELDS:
            report['numeric_budget_violations'].append({**row,'absolute_error':abs(row['left']-row['right']),'tolerance':report['energy_atol_j']})
        else:semantic.append(row)
    report['mission_differences']=semantic
    if error is not None:
        semantic.append(dict(path='/execution_validation',left=None,right=None,reason=error))
    execution=report.setdefault('execution_differences',[])
    if error is None:
        if left.get('pool')!=right.get('pool'):
            execution.append(dict(path='/pool',left=left.get('pool'),right=right.get('pool')))
        lrows=left.get('metrics',{}).get('episode_records',[])
        rrows=right.get('metrics',{}).get('episode_records',[])
        for i,(x,y) in enumerate(zip(lrows,rrows)):
            for key in ROW_EXECUTION:
                if x.get(key)!=y.get(key) or (key in x)!=(key in y):
                    execution.append(dict(path=f'/metrics/episode_records/{i}/{key}',left=x.get(key),right=y.get(key)))
    report['passed']=not semantic and not report['numeric_budget_violations']
    report['status']=('PASS' if report['passed'] else
        'MISSION_OR_IDENTITY_DIFFERENCE' if semantic else 'NUMERICAL_BUDGET_EXCEEDED')
    return report
