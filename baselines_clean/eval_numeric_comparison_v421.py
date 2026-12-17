"""Conservative comparison: exact identity/events; measured energy roundoff only."""
import math

VERSION='V421_FAST_FP32_COMPARISON_1'
# Measured short CPU case: 0.000244140625 J. Four times that observation,
# rounded to 0.001 J. This is a detection budget, not a long-rollout error proof.
ENERGY_ATOL_J=0.001
ENERGY_FIELDS={'sum_env_energy_j','sum_env_battery_delta_j',
 'sum_env_retirement_writeoff_j','sum_env_radio_energy_j','sum_env_avoidable_radio_j'}
IGNORED={'world_id','eval_chunk_seed'}

def required_diagnostics():
 from baselines_clean.rollout_diagnostics_v420 import ENV_DIAGNOSTICS
 optional={'reward_live_confirmation_adjustment','live_confirmation_drop_events','live_confirmation_reacquired_events'}
 finals={'gcs_false_positive_cells','battery_empty_uavs','local_any_uav_true_targets',
  'local_uav_uncertainty_sum_mean','local_gcs_target_gap'}
 return {('final_' if key in finals else 'mean_step_' if key in {'env_aoi','env_alive_count'} else 'sum_')+key for key in ENV_DIAGNOSTICS if key not in optional}

def compare_evaluations(left,right):
 report=dict(version=VERSION,energy_atol_j=ENERGY_ATOL_J,
  calibration_scope='measured CPU 3-tick case; conservative detection budget',
  numeric_differences=[],mission_differences=[])
 def difference(path,a,b,reason):
  a=str(a) if isinstance(a,float) and not math.isfinite(a) else a
  b=str(b) if isinstance(b,float) and not math.isfinite(b) else b
  report['mission_differences'].append(dict(path=path,left=a,right=b,reason=reason))
 def walk(a,b,path):
  if isinstance(a,dict) and isinstance(b,dict):
   for key in sorted(a.keys()|b.keys()):
    if key in IGNORED:continue
    p=path+'/'+key
    if key not in a or key not in b:difference(p,a.get(key),b.get(key),'missing field')
    else:walk(a[key],b[key],p)
  elif isinstance(a,list) and isinstance(b,list):
   if len(a)!=len(b):difference(path,len(a),len(b),'episode/list length')
   for i,(x,y) in enumerate(zip(a,b)):walk(x,y,path+'/'+str(i))
  elif a!=b:
   name=path.rsplit('/',1)[-1]
   numeric=(type(a) in (int,float) and type(b) in (int,float)
            and math.isfinite(a) and math.isfinite(b))
   if name in ENERGY_FIELDS and numeric:
    error=abs(a-b);accepted=error<=ENERGY_ATOL_J
    report['numeric_differences'].append(dict(path=path,left=a,right=b,
      absolute_error=error,tolerance=ENERGY_ATOL_J,accepted=accepted))
    if not accepted:difference(path,a,b,'energy error exceeds measured budget')
   else:difference(path,a,b,'exact field changed')
  elif isinstance(a,float) and not math.isfinite(a):
   difference(path,str(a),str(b),'nonfinite value')
 try:
  from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
  from baselines_clean.evaluation_seed_bank_v420 import seed_bank_id
  from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL,validate_independent_record
  required={'actor_sha256','seed_protocol','seed_bank_id','eval_seed_base','requested_episodes',
   'case_seeds','case_map_sha256','evaluation_source_digest','deterministic','paired_seed_bank',
   'vector_step','contact_rule','metrics'}
  row_required={'eval_seed','map_sha256','episode_return','episode_length','gcs_true_targets',
   'gcs_false_positive_cells','gcs_uncertainty_sum','safety_uav_step_events','gcs_data_offered',
   'gcs_data_received','gcs_data_unique_arrivals','gcs_data_delay_sum_us','gcs_pending_cohorts',
   'gcs_cohort_valid','gcs_cohort_matured','gcs_matured_pdr_pct','gcs_e2e_delay_ms',
   'diagnostics','aoi_valid_steps','world_id'}
  for item in (left,right):
   if not required<=item.keys():raise ValueError('missing evaluation metadata')
   n=item['requested_episodes'];base=item['eval_seed_base']
   if type(n) is not int or n<1 or type(base) is not int:raise ValueError('invalid episode budget')
   if item['seed_protocol']!=PROTOCOL:raise ValueError('requires independent V421 seed protocol')
   if item['deterministic'] is not True or item['paired_seed_bank'] is not True:raise ValueError('unpaired policy evaluation')
   for k in ('actor_sha256','seed_bank_id','evaluation_source_digest'):
    value=item[k]
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('invalid digest: '+k)
   if item['seed_bank_id']!=seed_bank_id(base,n,1,protocol=PROTOCOL):raise ValueError('incorrect seed bank identity')
   validate_independent_record(item,base,n)
   rows=item['metrics']['episode_records']
   if len(rows)!=n:raise ValueError('incomplete episode records')
   if any(not row_required<=r.keys() for r in rows):raise ValueError('missing episode fields')
   if any(not required_diagnostics()<=r['diagnostics'].keys() for r in rows):raise ValueError('missing diagnostic measurements')
   if any(type(r['eval_seed']) is not int or not isinstance(r['map_sha256'],str) or len(r['map_sha256'])!=64 for r in rows):raise ValueError('invalid episode identity')
   seeds=[r['eval_seed'] for r in rows];maps=[r['map_sha256'] for r in rows]
   if seeds!=list(range(base,base+n)) or seeds!=item['case_seeds'] or maps!=item['case_map_sha256']:raise ValueError('episode identity metadata mismatch')
   if item['metrics']!=summarize_episode_rows(rows):raise ValueError('aggregate inconsistent with episode records')
  # Chunk layouts and timings differ by execution design; retain them separately.
  execution={'eval_batch_envs','chunks'}
  report['execution_differences']=[]
  for key in sorted(left.keys()|right.keys()):
   if key in execution:
    if left.get(key)!=right.get(key):report['execution_differences'].append(dict(path='/'+key,left=left.get(key),right=right.get(key)))
   elif key not in left or key not in right:difference('/'+key,left.get(key),right.get(key),'missing field')
   else:walk(left[key],right[key],'/'+key)
 except (KeyError,TypeError,ValueError,AttributeError,IndexError,OverflowError) as error:
  difference('/validation',None,None,str(error))
 report['passed']=not report['mission_differences']
 return report
