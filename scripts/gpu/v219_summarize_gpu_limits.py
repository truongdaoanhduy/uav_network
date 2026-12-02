#!/usr/bin/env python3
"""Traceable original GPU run/Val100 comparison for V219 limits-only ablation."""
from pathlib import Path
from collections import OrderedDict
import json,csv,math
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v219_evidence')
O=Path('/workspace/v215_evidence')
V218=Path('/workspace/v218_evidence')
M=[
 ('V157_original',0,15.,5.,'control_matd3_1000',None),
 ('V219_accel_halved_absolute',0,15.,2.5,'v15_a2p5_absolute_T1000','v15_a2p5_absolute_T240_yaml'),
 ('V219_accel_doubled_absolute',0,15.,10.,None,'v15_a10_absolute_T240_yaml'),
 ('V219_speed_lower_absolute',0,10.,5.,'v10_a5_absolute_T1000','v10_a5_absolute_T240'),
 ('V218_elliptical_deltaV',1,15.,5.,'matd3_elliptical_T1000',None),
 ('V219_elliptical_deltaV_accel_halved',1,15.,2.5,None,'v15_a2p5_accelspace_T240'),
]
def read(p):return json.loads(Path(p).read_text())
baseline={x['name']:x for x in read(O/'V215_VAL100_PAIRED_SUMMARY.json')}
result=[]
for label,sem,v,a,long_dir,short_dir in M:
 for t in (200,1000):
  if t==1000 and long_dir is None:continue
  if label=='V157_original':
   row=baseline[f'control_matd3_t{t}']
   pt=read(O/'control_matd3_1000/V215_HORIZON1000_SUMMARY.json')['actor_probes'][str(t)]
   shield_file=O/'control_matd3_1000/world_shield_layers.jsonl'
   opt_file=O/'control_matd3_1000/critic_action_gradient.jsonl'
   metrics=row['metrics_mean'];episodes=1024 if t==1000 else None;updates=3492 if t==1000 else 452
  elif label=='V218_elliptical_deltaV':
   metrics=read(V218/f'paired_val100_matd3_elliptical_T{t}.json')['metrics_mean']
   d=read(V218/'matd3_elliptical_T1000/V218_TRAINING_VERIFIED.json')
   pt=d['probe'][str(t)]; episodes=1024 if t==1000 else 0;updates=3492 if t==1000 else 452
   shield_file=V218/'matd3_elliptical_T1000/world_shield_layers.jsonl'
   opt_file=V218/'matd3_elliptical_T1000/critic_action_gradient.jsonl'
  else:
   dir=long_dir if t==1000 or (t==200 and short_dir is None) else short_dir
   d=read(E/dir/'V219_VERIFIED.json')
   pt=d['probe'][str(t)];episodes=d['completed_episodes'];updates=d['learner_updates']
   shield_file=E/dir/'world_shield_layers.jsonl'
   opt_file=E/dir/'critic_action_gradient.jsonl'
   slug={'V219_accel_halved_absolute':'v15_a2p5_absolute',
    'V219_accel_doubled_absolute':'v15_a10_absolute',
    'V219_speed_lower_absolute':'v10_a5_absolute',
    'V219_elliptical_deltaV_accel_halved':'v15_a2p5_accelspace'}[label]
   metrics=read(E/f'val100_{slug}_T{t}.json')['results']
  assert isinstance(metrics,dict)
  data=dict(label=label,T=t,semantics=sem,vmax=v,amax=a,
    ratio_a_over_v=a/v,geometric_radial_alias_area_fraction_when_previous_velocity_zero=(1.-math.pi/4*min(a/v,1.)**2 if sem==0 else None),
    saturation_099=pt['action_abs_gt_099'],pretanh_abs_mean=pt['pretanh_abs_mean'],
    Return=metrics['return'],Discovery_pct=metrics['local_target_discovery_pct'],
    Delivery_pct=metrics['gcs_delivery_pct'],Coverage_pct=metrics['team_coverage_pct'],
    Safety_failures=metrics['safety_failed'],train_episodes_completed=episodes,updates=updates,
    train_seed=44,eval_seed=144044,heldout_worlds=100,precision='FP32',
    orig_v157_unchanged=True)
  # Shield logs measured at vector t from same budget. Snapshot 200 exists in T1000.
  rr=[json.loads(s) for s in shield_file.read_text().splitlines()]
  at=next((x for x in rr if x.get('vector_step')==t),None)
  data['shield_intervention_fraction_at_t']=at['shield_intervention_fraction_1e3'] if at else None
  data['shield_correction_l2_normalized_at_t']=at['shield_correction_l2_over_vmax'] if at else None
  q=[json.loads(s) for s in opt_file.read_text().splitlines()]
  data['max_logged_update']=q[-1]['updates'];data['final_logged_gradient_outward_sign_fraction']=q[-1]['q1_outward_frac']
  result.append(data)
out=ROOT/'docs/v219_speed_accel_limits'
out.mkdir(parents=True,exist_ok=True)
with (out/'REAL_GPU_VAL100_COMPARISON.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
(out/'REAL_GPU_VAL100_COMPARISON.json').write_text(json.dumps(
 dict(gpu='RTX3060',training_seed=44,eval_seed=144044,n_val_worlds=100,
 question='Would lowering vmax/amax remove MATD3 tanh saturation?',
 metric_scope='T200/T1000 chosen checkpoints on 64-world first observation probe; full 100 heldout worlds for mission metrics',
 underlying_files=['/workspace/v219_evidence','/workspace/v215_evidence','/workspace/v218_evidence'],
 full_training_20k_done=False,results=result),indent=2,ensure_ascii=False)+'\n')
for x in result:print(f"{x['label']} T{x['T']} satur={100*x['saturation_099']:.2f}% Return={x['Return']:.3f} Delivery={x['Delivery_pct']:.3f}% Coverage={x['Coverage_pct']:.3f}% shield={x['shield_intervention_fraction_at_t']}")
