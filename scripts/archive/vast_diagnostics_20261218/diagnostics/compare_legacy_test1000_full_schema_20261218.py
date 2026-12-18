from pathlib import Path
import json,hashlib,torch,collections
E=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
OUT=E/'legacy-vs-v2-full-schema-20261218';OUT.mkdir(exist_ok=False)
old_path=E/'release4000/deferred/heldout_test.json'
new_path=E/'final-test1000-20261218/heldout_test.json'
a=json.loads(old_path.read_text());b=json.loads(new_path.read_text())
energy={'sum_env_energy_j','sum_env_battery_delta_j','sum_env_retirement_writeoff_j','sum_env_radio_energy_j','sum_env_avoidable_radio_j'}
ignore={'world_id','eval_chunk_seed','pool_world_id'}
def flat(x,path=''):
 out={}
 if isinstance(x,dict):
  for k,v in sorted(x.items()):
   if k not in ignore:out.update(flat(v,path+'/'+k))
 elif isinstance(x,list):
  for i,v in enumerate(x):out.update(flat(v,path+'/'+str(i)))
 else:out[path]=x
 return out
science=[];numeric=[];cases=set();fields=collections.Counter();target=[]
for i,(x,y) in enumerate(zip(a['metrics']['episode_records'],b['metrics']['episode_records'])):
 assert x['eval_seed']==y['eval_seed'] and x['map_sha256']==y['map_sha256']
 l,r=flat(x),flat(y)
 for key in sorted(l.keys()|r.keys()):
  if l.get(key)!=r.get(key) or (key in l)!=(key in r):
   row=dict(case_id=i,seed=x['eval_seed'],path=key,left=l.get(key),right=r.get(key))
   if key.rsplit('/',1)[-1] in energy:
    row['absolute_error']=abs(row['left']-row['right']);numeric.append(row)
   else:
    science.append(row);cases.add(i);fields[key]+=1
    if key=='/gcs_true_targets':target.append(row)
l=flat({k:v for k,v in a['metrics'].items() if k!='episode_records'})
r=flat({k:v for k,v in b['metrics'].items() if k!='episode_records'})
aggregate=[dict(path=k,left=l.get(k),right=r.get(k),category='energy' if k.rsplit('/',1)[-1] in energy else 'non_energy') for k in sorted(l.keys()|r.keys()) if l.get(k)!=r.get(k) or (k in l)!=(k in r)]
paths=[E/'release4000/short_train/actor_bank/actor_step00000000.pt',E/'final-production-pool-20261218-r2/short_train/actor_bank/actor_step00000000.pt']
s=[torch.load(p,map_location='cpu',weights_only=True)['actor_state'] for p in paths]
assert s[0].keys()==s[1].keys()
equal=all(x.dtype==s[1][k].dtype and x.shape==s[1][k].shape and x.numpy().tobytes()==s[1][k].numpy().tobytes() for k,x in s[0].items())
def digest(state):
 h=hashlib.sha256()
 for k,v in sorted(state.items()):h.update(k.encode()+str(v.dtype).encode()+str(tuple(v.shape)).encode()+v.contiguous().numpy().tobytes())
 return h.hexdigest()
summary=dict(status='NOT_EQUIVALENT',scope='Historical f297 native1000 vs a2fa numericV2 Test1000, all retained row fields except execution identifiers. No source/checkpoint relabeling and no threshold used to excuse mission differences.',
 old_raw_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),new_raw_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),
 same_actor_tensor_bytes=equal,actor_tensor_count=len(s[0]),actor_tensor_digests=[digest(v) for v in s],
 same_case_seeds=a['case_seeds']==b['case_seeds'],same_map_hashes=a['case_map_sha256']==b['case_map_sha256'],
 old_actor_file_sha256=a['actor_sha256'],new_actor_file_sha256=b['actor_sha256'],
 old_evaluator_source_digest=a['evaluation_source_digest'],new_evaluator_source_digest=b['evaluation_source_digest'],
 episode_count=1000,non_energy_changed_episode_count=len(cases),non_energy_different_fields=len(science),energy_different_fields=len(numeric),
 non_energy_field_counts=dict(fields),target_differences=target,
 old_numeric_protocol=a.get('evaluation_numeric_protocol'),new_numeric_protocol=b.get('evaluation_numeric_protocol'),
 interpretation='Energy differences combine FP32-vsFP64 accumulation and possible trajectory changes. A separate same-E1/same-FP64-probe experiment isolates Actor layout for one8-to2target case. This report does not declare a preferred numeric reference.')
for name,data in [('SUMMARY.json',summary),('non_energy_differences.json',science),('energy_differences.json',numeric),('aggregate_differences.json',aggregate)]:
 (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False))
print(json.dumps(summary))
