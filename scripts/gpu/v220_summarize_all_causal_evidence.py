#!/usr/bin/env python3
"""V220 numerical audit: derive every row from original bounded RTX3060 JSON, no hand-entered output claims."""
from pathlib import Path
import json,csv,math,hashlib
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v220_evidence')
D=ROOT/'docs/v220_causal_tanh'
D.mkdir(parents=True,exist_ok=True)
ACTOR_SRC=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ACTOR_SRC)=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
assert sha(SCENARIO)=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
conditions=[
 ('matd3','control','control_original_240'),
 ('matd3','critic_frozen','critic_frozen_240'),
 ('matd3','reward_zero','reward_zero_240'),
 ('matd3','terminal_one','terminal_one_240'),
 ('matd3','actor_frozen','actor_frozen_240'),
 ('matd3','critic_action_blind','critic_action_blind_240'),
 ('matd3','actor_sgd','actor_sgd_240'),
 ('matd3','critic_frozen_actor_sgd','critic_frozen_actor_sgd_240'),
 ('matd3','critic_frozen_adam_eps001','critic_frozen_adam_eps001_240'),
 ('masac','control','masac_control_240'),
 ('masac','critic_frozen','masac_critic_frozen_240'),
 ('masac','masac_alpha_zero','masac_alpha_zero_240'),
 ('masac','masac_alpha_zero_critic_frozen','masac_alpha_zero_critic_frozen_240'),
]
rows=[]
for alg,mode,folder in conditions:
 p=E/folder
 data=json.loads((p/'V220_CAUSAL_RESULT.json').read_text())
 status=json.loads((p/'bounded_result.json').read_text())
 assert status['world_steps']==240 and status['updates']==452
 if 'probe' in data:
  t0=data['probe']['0'];t100=data['probe']['100'];t200=data['probe']['200'];grad=data['gradient']
  z=lambda p:p['pretanh_abs_mean'];s=lambda p:p['action_abs_gt_099']
  q448=grad['448']['dq1_da_abs_mean'];out448=grad['448']['q1_outward_frac']
 else:
  t0=data['actor']['0'];t100=data['actor']['100'];t200=data['actor']['200'];grad=data['gradients']
  z=lambda p:p['z_abs'];s=lambda p:p['saturation']
  q448=grad['448']['Q1_action_gradient'];out448=grad['448']['Q1_outward']
 log=E/folder/'v220_masac_entropy_trace.jsonl'
 alpha=None
 if log.exists():
  lines=[json.loads(v) for v in log.read_text().splitlines() if v]
  assert len(lines)>=2
  alpha=lines[-1]['alpha']
 rows.append(dict(algorithm=alg,intervention=mode,
   pure_vanilla=(mode=='control'),saturation_T0=s(t0),saturation_T100=s(t100),
   saturation_T200=s(t200),mean_abs_z_T0=z(t0),mean_abs_z_T200=z(t200),
   Q1_abs_gradient_update448=q448,Q1_outward_fraction_update448=out448,
   SAC_alpha_last_logged=alpha,real_cuda='RTX3060',train_seed=44,worlds=1024,
   batch=2048,U=4,updates=452,vector_steps=240,
   actor_opt='Adam' if mode not in ('actor_sgd','critic_frozen_actor_sgd') else 'SGD',
   actor_lr=3e-4,TD3_delay=2 if alg=='matd3' else None,
   original_V157_YAML_sha256=sha(SCENARIO)))
assert len(rows)==13
with (D/'V220_REAL_GPU_CAUSAL_INTERVENTIONS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
offline=json.loads((E/'OFFLINE_RANDOM_CRITIC_ADAM_SGD_12SEEDS.json').read_text())
obs=json.loads((E/'OFFLINE_OBSERVATION_CAUSAL_ABLATIONS_12SEEDS.json').read_text())
def agg(samples,conditions):
 return {cond:{alg:dict(
  mean_sat=sum(x['saturation_abs_gt099'] if 'saturation_abs_gt099' in x else x['snapshots'][-1]['sat_component_gt099']
               for x in samples if x.get('condition',cond)==cond and x['optimizer']==alg)/12,
  n_all_sat=sum((x['saturation_abs_gt099'] if 'saturation_abs_gt099' in x else x['snapshots'][-1]['sat_component_gt099'])>=.99
               for x in samples if x.get('condition',cond)==cond and x['optimizer']==alg)) for alg in ('adam','sgd')}
  for cond in conditions}
summary=dict(
 full_source_algo_sha=sha(ACTOR_SRC),original_yaml_sha=sha(SCENARIO),
 training_note='All original source unchanged, all optimizer/reward ablations are isolated interventions, not vanilla baselines',
 real_gpu_matd3_masac=rows,
 offline_original_12seeds=agg(offline['record'],['original_full_features_and_3318_critic_state']),
 offline_observation_causality=agg(obs['data'],['all_features_zero','telemetry_only','low_dim_critic']),
 published_primary_sources=[
  'https://github.com/sfujim/TD3/blob/master/TD3.py',
  'https://proceedings.mlr.press/v80/fujimoto18a.html',
  'https://proceedings.mlr.press/v119/wang20x.html',
  'https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/',
  'https://proceedings.mlr.press/v162/nikishin22a.html',
  'https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html',
 ],
 limitations=['1 training seed 44; separate 12-seed OFFLINE frozen random critic tests are NOT multi-seed real training',
              'T200 diagnostic only; prior V217/V219 have 1000-vector-step controls',
              'Intervention modes other than control do NOT constitute original TD3/SAC',
              'Only original V157 100-world Val100 mission control; no mission Val100 performed for nonvanilla intervention',
              'No quantitative percentage allocation of responsibility among critic, Adam, replay and environment'],
 )
(D/'V220_CAUSAL_EVIDENCE_AGGREGATED.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print('COMPILED',len(rows),'real training interventions')
for r in rows:print(r['algorithm'],r['intervention'],'sat200',round(r['saturation_T200'],5),'z200',round(r['mean_abs_z_T200'],4),
   'Q1grad448',round(r['Q1_abs_gradient_update448'],6),'alpha',r['SAC_alpha_last_logged'])
print('OFFLINE ORIGINAL',summary['offline_original_12seeds'])
print('OFFLINE_OBS',summary['offline_observation_causality'])
