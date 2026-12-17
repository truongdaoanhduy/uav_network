import copy
from baselines_clean.eval_numeric_comparison_v421 import compare_evaluations,required_diagnostics

def sample():
 from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
 row=dict(eval_case_id=0,eval_seed=44,map_sha256='a'*64,world_id=0,episode_return=1.,
 episode_length=3,gcs_true_targets=10.,gcs_false_positive_cells=0.,gcs_uncertainty_sum=100.,
 safety_uav_step_events=0.,gcs_data_offered=1,gcs_data_received=1,gcs_data_unique_arrivals=1,
 gcs_data_delay_sum_us=10,gcs_pending_cohorts=0,gcs_cohort_valid=True,gcs_cohort_matured=True,
 gcs_matured_pdr_pct=100.,gcs_e2e_delay_ms=.01,aoi_valid_steps=3,
 diagnostics={**dict.fromkeys(required_diagnostics(),0.),'sum_env_energy_j':3257.910888671875})
 return dict(actor_sha256='c'*64,seed_protocol='V421_INDEPENDENT_EPISODE_SEEDS_1',
 seed_bank_id=__import__('baselines_clean.evaluation_seed_bank_v420',fromlist=['seed_bank_id']).seed_bank_id(44,1,1,protocol='V421_INDEPENDENT_EPISODE_SEEDS_1'),eval_seed_base=44,requested_episodes=1,
 evaluation_source_digest='e'*64,deterministic=True,paired_seed_bank=True,vector_step=0,contact_rule='v420',
 case_seeds=[44],case_map_sha256=['a'*64],metrics=summarize_episode_rows([row]))

def test_measured_roundoff_is_recorded():
 a=sample();b=copy.deepcopy(a);b['metrics']['episode_records'][0]['diagnostics']['sum_env_energy_j']=3257.9111328125
 b['metrics']['diagnostics']['sum_env_energy_j']=3257.9111328125
 r=compare_evaluations(a,b)
 assert r['passed'] and len(r['numeric_differences'])==2
 assert r['numeric_differences'][0]['absolute_error']==0.000244140625

def test_mission_changes_never_hidden_by_numeric_tolerance():
 for key,value in [('gcs_true_targets',11),('safety_uav_step_events',1),('eval_seed',45),('map_sha256','b'*64)]:
  a=sample();b=copy.deepcopy(a);b['metrics']['episode_records'][0][key]=value
  assert not compare_evaluations(a,b)['passed']

def test_large_energy_error_missing_episode_and_unknown_changes_fail():
 a=sample();b=copy.deepcopy(a);b['metrics']['episode_records'][0]['diagnostics']['sum_env_energy_j']+=1
 assert not compare_evaluations(a,b)['passed']
 b=copy.deepcopy(a);b['metrics']['episode_records']=[]
 assert not compare_evaluations(a,b)['passed']
 b=copy.deepcopy(a);b['metrics']['episode_records'][0]['extra']=0
 assert not compare_evaluations(a,b)['passed']


def test_missing_same_fields_truncated_and_corrupt_aggregate_fail():
 a=sample();b=copy.deepcopy(a)
 del a['actor_sha256'];del b['actor_sha256']
 assert not compare_evaluations(a,b)['passed']
 a=sample();b=copy.deepcopy(a)
 a['requested_episodes']=b['requested_episodes']=100
 assert not compare_evaluations(a,b)['passed']
 a=sample();b=copy.deepcopy(a);b['metrics']['mean_episode_return']+=1
 assert not compare_evaluations(a,b)['passed']
 a=sample();b=copy.deepcopy(a)
 for item in (a,b):del item['metrics']['episode_records'][0]['gcs_true_targets']
 assert not compare_evaluations(a,b)['passed']


def test_missing_diagnostics_and_malformed_map_fail():
 from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
 a=sample();b=copy.deepcopy(a)
 for item in (a,b):
  item['metrics']['episode_records'][0]['diagnostics']={}
  item['metrics']=summarize_episode_rows(item['metrics']['episode_records'])
 assert not compare_evaluations(a,b)['passed']
 a=sample();b=copy.deepcopy(a)
 for item in (a,b):
  item['case_map_sha256']=['z'*64]
  item['metrics']['episode_records'][0]['map_sha256']='z'*64
 assert not compare_evaluations(a,b)['passed']
