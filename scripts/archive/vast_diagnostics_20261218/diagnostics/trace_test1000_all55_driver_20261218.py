"""Expand the causal check to all55 cases with retained non-energy differences."""
from pathlib import Path
import json,os,subprocess,time,hashlib
E=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while not (E/'test1000-seven-target-cases-20261218/SUMMARY.json').exists():
 time.sleep(2)
OUT=E/'test1000-all55-causal-20261218';OUT.mkdir(exist_ok=False)
worker=E/'trace_test1000_all55_worker_20261218.py'
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
for mode in ('native1000','pool40x100'):
 print('START',mode,flush=True)
 with (OUT/(mode+'.log')).open('x') as log:
  code=subprocess.run(['/root/uav-v421-venv/bin/python',str(worker),mode],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 if code:
  (OUT/'STATUS.json').write_text(json.dumps(dict(status='FAILED',mode=mode,exit_code=code)))
  raise RuntimeError('Controlled55-case trace failed; inspect retained log')
 print('DONE',mode,flush=True)
a=json.loads((OUT/'native1000.json').read_text());b=json.loads((OUT/'pool40x100.json').read_text())
old=json.loads((E/'release4000/deferred/heldout_test.json').read_text())
new=json.loads((E/'final-test1000-20261218/heldout_test.json').read_text())
energy={'sum_env_energy_j','sum_env_battery_delta_j','sum_env_retirement_writeoff_j','sum_env_radio_energy_j','sum_env_avoidable_radio_j'}
ignored={'world_id','eval_chunk_seed','pool_world_id','eval_case_id','eval_seed','map_sha256','case_id'}
def leaves(x,p=''):
 if isinstance(x,dict):
  result={}
  for k,v in x.items():
   if k in ignored or k in energy:continue
   result.update(leaves(v,p+'/'+k))
  return result
 return {p:x}
def delta(left,right,c):
 l,r=leaves(left),leaves(right)
 return [dict(case_id=c,path=k,left=l.get(k),right=r.get(k)) for k in sorted(set(l)|set(r))
         if k not in l or k not in r or l[k]!=r[k] or isinstance(l[k],bool)!=isinstance(r[k],bool)]
bad_old=[];bad_new=[];controlled=[]
assert a['case_ids']==b['case_ids'] and a['case_seeds']==b['case_seeds'] and a['case_map_sha256']==b['case_map_sha256']
assert a['actor_sha256']==b['actor_sha256']
assert a['initial_observation_sha256']==b['initial_observation_sha256']
for c,x,y in zip(a['case_ids'],a['episode_records'],b['episode_records']):
 bad_old.extend(delta(old['metrics']['episode_records'][c],x,c))
 bad_new.extend(delta(new['metrics']['episode_records'][c],y,c))
 controlled.extend(delta(x,y,c))
summary=dict(status='COMPLETE',physical_worlds=55,horizon=1000,identical_initial_observations=True,
 same_actor=True,same_case_seeds=True,same_map_hashes=True,
 native_vs_historical_non_energy_mismatches=len(bad_old),
 canonical_vs_historical_non_energy_mismatches=len(bad_new),
 controlled_non_energy_difference_count=len(controlled),
 controlled_changed_episode_count=len({d['case_id'] for d in controlled}),
 fully_reproduces_historical_non_energy_records=not bad_old and not bad_new,
 scope='All55 changed cases; physical batch fixed at55, only Actor layout varied. No policy/reference selection using Test.',
 energy_comparison='Excluded from historical equivalence because old observer used FP32 accumulation; FP64 observer same for both controlled modes.',
 reference_choice='PENDING_OWNER')
for name,data in [('SUMMARY.json',summary),('native_vs_historical.json',bad_old),
 ('canonical_vs_historical.json',bad_new),('controlled_non_energy_differences.json',controlled)]:
 (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print(json.dumps(summary),flush=True)
