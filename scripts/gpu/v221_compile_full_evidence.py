#!/usr/bin/env python3
"""Source-derived matched V221 GPU T200/T1000 full Val100 results, 14-case synthetic Q factorial."""
from pathlib import Path
import json,csv,hashlib
import torch
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v221_evidence')
B=Path('/workspace/v220_evidence')
V215=Path('/workspace/v215_evidence')
D=ROOT/'docs/v221_factorial_mask_init_regularization'
D.mkdir(parents=True,exist_ok=True)
def j(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
base={d['name']:d for d in j(V215/'V215_VAL100_PAIRED_SUMMARY.json')}
variants=[
 ('vanilla','original_MATD3',200,V215/'control_matd3_1000',None),
 ('vanilla','original_MATD3',1000,V215/'control_matd3_1000',None),
 ('alive','actor_alive_mask',200,E/'actor_alive_mask_T240',None),
 ('alive','actor_alive_mask',1000,E/'actor_alive_mask_T1000',E/'val100_alive_mask_T1000.json'),
 ('preg','pre_tanh_L2_0p001',200,E/'preg_T240',E/'val100_preg_T200.json'),
 ('preg','pre_tanh_L2_0p001',1000,E/'preg_T1000',E/'val100_preg_T1000.json'),
 ('smallinit','DDPG_last_uniform_0p003',200,E/'small_ddpg_T240',E/'val100_small_ddpg_T200.json'),
 ('orthoinit','orthogonal_final_gain_0p01',200,E/'orthogonal_small_T240',E/'val100_orthogonal_small_T200.json'),
 ('adam_eps','Adam_actor_eps_0p01',200,E/'adam_eps001_T240',None),
 ('adam_eps','Adam_actor_eps_0p01',1000,E/'adam_eps001_T1000',E/'val100_adam_eps001_T1000.json'),
 ('adamw','AdamW_actor_wd_0p01',200,E/'adamw_wd01_T240',None),
]
rows=[]
def policy_checkpoints_equal(x,y):
 a=torch.load(x,map_location='cpu',weights_only=True)['actors']
 b=torch.load(y,map_location='cpu',weights_only=True)['actors']
 return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
assert policy_checkpoints_equal(E/'actor_alive_mask_T240/actors/actor_step00000200.pt',V215/'control_matd3_1000/actors/actor_step00000200.pt')
assert policy_checkpoints_equal(E/'actor_alive_mask_T1000/actors/actor_step00001000.pt',V215/'control_matd3_1000/actors/actor_step00001000.pt')
for grp,mode,t,folder,vfile in variants:
 if grp=='vanilla':
  x=base[f'control_matd3_t{t}'];met=x['metrics_mean']
  probe=j(V215/'control_matd3_1000/V215_HORIZON1000_SUMMARY.json')['actor_probes'][str(t)]
  sat=probe['action_abs_gt_099']
  z=probe['pretanh_abs_mean']
 elif (folder/'V221_VERIFIED.json').is_file():
  x=j(folder/'V221_VERIFIED.json')
  sat=x['actor_saturation'][str(t)];z=x['actor_z'][str(t)]
  if grp=='alive' and t==200:met=base['control_matd3_t200']['metrics_mean']
  elif vfile and vfile.exists():met=j(vfile)['metrics_mean']
  else:met=None
 else:
  continue
 geom=E/f'geometry_{"control" if grp=="vanilla" else grp if grp in ("preg", "alive") else grp}_T1000.json'
 if geom.exists() and t==1000:
  disk=j(geom)['disk_outside_fraction']
 else:disk=None
 rows.append(dict(t=t,variant=mode,actor_saturation_fraction=sat,mean_abs_z=z,
  disk_outside_fraction_initial_64worlds=disk,
  Val100_return=met['return'] if met else None,
  Val100_delivery_pct=met['gcs_delivery_pct'] if met else None,
  Val100_coverage_pct=met['team_coverage_pct'] if met else None,
  Val100_discovery_pct=met['local_target_discovery_pct'] if met else None,
  metrics_available=met is not None,
  train_seed=44,eval_seed=144044,Val_worlds=100,LR=.0003,TD3_policy_delay=2,
  envs=1024,batch=2048,U=4,compute_FP32=True,
  original_model_source_untouched=True,original_scenario_yaml_untouched=True,
  method_is_vanilla=(grp=='vanilla')))
with (D/'V221_REAL_GPU_T200_T1000_VAL100.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
matrix=j(E/'V221_SYNTHETIC_Q_14_FACTORIAL_REAL_WARP_INIT_CPU_FP32_SEED44.json')
synthetic=[dict(name=r['name'],init_z=r['snapshots']['0']['z_abs'],
 final_z=r['snapshots']['150']['z_abs'],saturation=r['snapshots']['150']['sat'],
 disk_out_fraction=r['snapshots']['150']['disk_out'],optim=r['optimizer'],
 Q_type=r['q_objective'],init=r['last_layer_init'],eps=r['Adam_eps']) for r in matrix['rows']]
with (D/'V221_SYNTHETIC_Q_FACT_14_CASES.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(synthetic[0]));w.writeheader();w.writerows(synthetic)
expected_init=sorted([r for r in rows if r['t']==200 and 'DDPG' in r['variant'] or r['t']==200 and 'orthogonal_final' in r['variant']],key=lambda x:x['variant'])
# Synthetic is not training evidence; separate rows and explicit disclaimer.
report=dict(source_commit='will be set by Git commit after report creation',training_seed=44,
  baseline_source_sha=sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'),
  baseline_V157_sha=sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'),
  actor_t200_bitwise_mask_vs_vanilla=True,actor_t1000_bitwise_mask_vs_vanilla=True,
  GPU_real_training=rows,synthetic_analytic_Q_CPU_experiment=synthetic,
  scope='Training results: single seed44 and T<=1000, not 20,000 episodes; 14 synthetic cases: initial GPU Warp obs, CPU analytic Q, not full training',
  sources=['https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py','https://github.com/sfujim/TD3/blob/master/TD3.py',
           'https://proceedings.mlr.press/v119/wang20x.html',
           'https://arxiv.org/abs/2509.12833',
           'https://arxiv.org/abs/2110.11222'])
(D/'V221_PROVENANCE_AND_NUMERIC_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print('V221_GPU_ROWS',len(rows),'SYNTH_CASES',len(synthetic))
for a in rows:print(a['variant'],'T',a['t'],'sat',round(a['actor_saturation_fraction']*100,2),'return',a['Val100_return'],'delivery',a['Val100_delivery_pct'],'coverage',a['Val100_coverage_pct'])
