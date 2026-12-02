#!/usr/bin/env python3
"""Aggregate only *existing real GPU* V223 runs and paired heldout Val100, never invent missing metrics."""
from pathlib import Path
import json,csv,hashlib
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v223_evidence')
O=ROOT/'docs/v223_strict_vanilla_causal'
O.mkdir(exist_ok=True,parents=True)
A_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
S_SHA='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def j(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')==A_SHA
assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==S_SHA
rows=[]
hist={x['name']:x for x in j('/workspace/v215_evidence/V215_VAL100_PAIRED_SUMMARY.json')}
for a,t in [('matd3',200),('matd3',1000),('masac',200)]:
 x=hist[f'control_{a}_t{t}']['metrics_mean']
 rows.append(dict(algorithm=a,intervention='V157_original_control',cost_lambda=0.0,vector_checkpoint=t,
  tanh_saturation=(1.0 if a=='matd3' else 0.0),pre_tanh_abs_mean=None,
  return_val100=x['return'],delivery_pct=x['gcs_delivery_pct'],coverage_pct=x['team_coverage_pct'],
  safety_failed=x['safety_failed'],source='V215 verified original prior GPU',
  real_gpu_training=True,source_code_algorithm_original=True,source_code_V157_yaml_original=True,
  reward_seen_by_learner_changed=False,training_seed=44,eval_seed=144044,eval_worlds=100,
  actor_gradient_RMS_ratio=None,critic_action_kink_fraction=None,alpha=None))
for p in sorted(E.glob('*/V223_CAUSAL_RESULT.json')):
 d=j(p);folder=p.parent
 geom=folder/'v223_state_action_gradient_geometry.jsonl'
 if geom.is_file():
  g=[json.loads(x) for x in geom.read_text().splitlines()]
  last=g[-1]['gradient_metrics']
  ratio=sum(i['gradient_rms_ratio_action_over_state'] for i in last)/len(last)
  kink=sum(i['finite_difference_kink_fraction'] for i in last)/len(last)
 else:ratio=kink=None
 updates=folder/'bounded_result.optimizer.jsonl'
 alpha=None
 if d['algorithm']=='masac':
  opts=[json.loads(l)['metrics'] for l in updates.read_text().splitlines()]
  alpha=opts[-1].get('alpha_mean')
 for tstr,probe in d['actor_probes'].items():
  t=int(tstr)
  if t==0:continue
  val=E/f'val100_{folder.name}.json'
  if t not in (200,1000):continue
  if t==200 and d['vector_steps']!=240:continue
  if t==1000 and d['vector_steps']!=1000:continue
  metrics=j(val)['metrics_mean'] if val.is_file() else None
  rows.append(dict(algorithm=d['algorithm'],intervention=d['cost'],cost_lambda=d['weight'],vector_checkpoint=t,
    tanh_saturation=probe['saturation'],pre_tanh_abs_mean=probe['mean_abs_z'],
    return_val100=metrics['return'] if metrics else None,
    delivery_pct=metrics['gcs_delivery_pct'] if metrics else None,
    coverage_pct=metrics['team_coverage_pct'] if metrics else None,
    safety_failed=metrics['safety_failed'] if metrics else None,
    source=str(folder),real_gpu_training=True,
    source_code_algorithm_original=True,source_code_V157_yaml_original=True,
    reward_seen_by_learner_changed=d['modified_MDP'],training_seed=44,eval_seed=144044,
    eval_worlds=100 if metrics else None,actor_gradient_RMS_ratio=ratio,
    critic_action_kink_fraction=kink,alpha=alpha))
with (O/'V223_REAL_GPU_ALL_CASES_AND_VAL100.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
summary=dict(original_actor_SHA=A_SHA,original_scenario_SHA=S_SHA,
  training_seed=44,FP32_network=True,FP32_replay=True,
  original_V157_same_MDP_only_if_intervention_none=True,
  E=1024,B=2048,U=4,lr_actor=0.0003,lr_critic=0.0003,
  MATD3_policy_delay=2,Val100_eval_seed=144044,control_reuse='V215 original paired T200/T1000',
  full_20000_episode_training_completed=False,performance_5_to_10_train_seeds_completed=False,
  rows=rows,notes=[
  'V223 penalty only modifies learner replay reward; world physical V157 reward and safety shield unchanged.',
  'Only the none cost mode with original scenario is same vanilla algorithm + same V157 MDP; all nonzero weights define alternate training MDP.',
  'MASAC is original Gaussian entropy SAC, no added regularizers, not presumed universally nonsaturating beyond tested steps.',
  'State-vs-action gradient ratio uses per-coordinate RMS and is NOT inferred from 12/3330 input dimensional ratio.',
  'Piecewise-linear ReLU network can have interior maxima at kinks; not globally affine because Hessian zero almost everywhere.',
  'MATD3 V218 delta-v already tested; not recounted as new V223 experiment.',
  'No model modifications for SOP/SimBa/RLPD/FastTD3/C51/etc; these would violate user strict original constraint.'],
 expected_args='docs/v223_strict_vanilla_causal/V223_PREPARED_UNEXECUTED_20K_STRICT_VANILLA.sh')
(O/'V223_EVIDENCE_PROVENANCE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print('COMPILED',len(rows),'rows')
for d in rows:
 print(d['algorithm'],d['intervention'],d['cost_lambda'],d['vector_checkpoint'],
      'sat',d['tanh_saturation'],'return',d['return_val100'],'delivery',d['delivery_pct'],'cov',d['coverage_pct'])
