#!/usr/bin/env python3
"""Aggregate ONLY source-backed V222 CUDA tests with paired ORIGINAL V157 Val100."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v222_evidence')
OLD=Path('/workspace/v215_evidence')
OUT=ROOT/'docs/v222_reward_observation_causality'
OUT.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
baselines={r['name']:r for r in read(OLD/'V215_VAL100_PAIRED_SUMMARY.json')}
rows=[]
for t in (200,1000):
 b=baselines[f'control_matd3_t{t}']['metrics_mean']
 bp=read(OLD/'control_matd3_1000/V215_HORIZON1000_SUMMARY.json')['actor_probes'][str(t)]
 rows.append(dict(mode='original_vanilla',vector_step=t,component_index='',
  saturation=bp['action_abs_gt_099'],mean_abs_z=bp['pretanh_abs_mean'],
  return_mean=b['return'],delivery_pct=b['gcs_delivery_pct'],coverage_pct=b['team_coverage_pct'],
  evaluation_correct_input=True,Val100=True,train_seed=44,eval_seed=144044,
  gpu='RTX3060',FP32=True,original_source=True,intervention=False))
for mode in ('drop_firstvisit','drop_delivery','drop_shield_penalty','obs_map_zero'):
 p=E/(mode+'_T240')
 d=read(p/'V222_VERIFIED.json')
 assert d['vector_steps']==240 and d['updates']==452 and d['FP32']
 # first 240 run map probe did not store its numbers in initial V222_VERIFIED;
 # external matched, source-masked actor probe output is used for that case only.
 if mode=='obs_map_zero':
  z=read(p/'actor_probe_T200_matched_masked_observation.json')
  sat=z['saturation_per_coord099'];abz=z['z_abs_mean']
 else:
  sat=d['probe']['200']['sat'];abz=d['probe']['200']['z']
 rows.append(dict(mode=mode,vector_step=200,
    component_index={'drop_firstvisit':0,'drop_delivery':1,'drop_shield_penalty':5,'obs_map_zero':'input[14:514]'}[mode],
    saturation=sat,mean_abs_z=abz,return_mean='',delivery_pct='',coverage_pct='',
    evaluation_correct_input=(mode=='obs_map_zero'),Val100=False,train_seed=44,eval_seed='',
    gpu='RTX3060',FP32=True,original_source=True,intervention=True))
for mode in ('drop_firstvisit','obs_map_zero'):
 p=E/(mode+'_T1000')
 d=read(p/'V222_VERIFIED.json')
 assert d['vector_steps']==1000 and d['updates']==3492
 val=read(E/f'val100_{mode}_T1000.json')
 assert val['eval_seed']==144044 if 'eval_seed' in val else val['seed']==144044
 m=val['metrics_mean']
 rows.append(dict(mode=mode,vector_step=1000,component_index=0 if mode=='drop_firstvisit' else 'input[14:514]',
   saturation=d['probe']['1000']['sat'],mean_abs_z=d['probe']['1000']['z'],
   return_mean=m['return'],delivery_pct=m['gcs_delivery_pct'],coverage_pct=m['team_coverage_pct'],
   evaluation_correct_input=True,Val100=True,train_seed=44,eval_seed=144044,
   gpu='RTX3060',FP32=True,original_source=True,intervention=True))
with (OUT/'V222_GPU_REWARD_OBS_VAL100_MATRIX.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader();w.writerows(rows)
t=read(E/'drop_firstvisit_T240/v222_reward_component_diagnosis.jsonl') if False else None
trace=[]
for mode in ('drop_firstvisit','drop_delivery','drop_shield_penalty'):
 for part in ('T240','T1000'):
  p=E/(f'{mode}_{part}')/'v222_reward_component_diagnosis.jsonl'
  if p.exists():
   for line in p.read_text().splitlines():
    d=json.loads(line)
    trace.append(dict(horizon=part,**d))
with (OUT/'V222_REWARD_COMPONENT_CAUSAL_TRACES.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(trace[0]))
 w.writeheader();w.writerows(trace)
out=dict(rows=rows,reward_component_trace=trace,
  proof_control='Matched seed44/E1024/B2048/U4, FP32, lr3e-4, delay2, frozen V157 and learner source',
  V222_reward_intervention='Replay learner reward only: reward - specific Warp post-step reward_components value; physical reward/terrain/shield untouched',
  V222_map_intervention='Zero actor local encoded observation spatial map [14:514] before training and before evaluation; all 553 input dimensions preserved',
  uncertainty='1 training seed; no 20k/multi-training-seed; ablations are NOT original vanilla MATD3; original V215 baseline matched across run collection',
  original_actor_source_sha256=sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'),
  original_V157_scenario_sha256=sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'))
(OUT/'V222_PROVENANCE_AND_NUMERIC_AUDIT.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('V222_COMPILER_PASS',len(rows),'rows',len(trace),'reward traces')
for r in rows:
 print(r['mode'],r['vector_step'],'sat',round(r['saturation'],5),'z',round(r['mean_abs_z'],4),
    'return',r['return_mean'],'delivery',r['delivery_pct'],'coverage',r['coverage_pct'])
