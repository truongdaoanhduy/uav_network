#!/usr/bin/env python3
"""Summarize REAL GPU V215 tests + exact paired-100-world comparison.

Do not invent validation results. Paired 95% t intervals conditional on seed44
and heldout bank; NOT confidence over independent training seeds.
"""
from __future__ import annotations
import json,hashlib,math,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v215_evidence')
D=ROOT/'docs/v215_action_aliasing'
D.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(Path(path).read_text())
runs={}
for p in sorted(E.glob('*/V214_VERIFIED_RESULT.json')):
    d=read(p)
    k=p.parent.name
    z=d['critic_action_live_measurements'][-1]
    shield=d['shield_layers_live_measurements'][-1]
    cp=d['actor_checkpoint_probes']['200']
    runs[k]={'variant':k,'algorithm':d['mode'] if d['mode']!='matd3_preg' else 'matd3',
      'GPU_240_completed':True,'vector_steps':240,'T200_saturation_gt_0_99':cp['action_abs_gt_099'],
      'T200_mean_abs_z':cp['pretanh_abs_mean'],'T240_mean_abs_z_live':z['mean_abs_z'],
      'T240_critic_dq1_da_abs':z['dq1_da_abs_mean'],'T240_dq1_dz_abs':z['dQ1_dz_abs_mean'],
      'T240_q1_outward_frac':z['q1_outward_frac'],
      'T240_proposed_action_radius_gt1_frac':shield['unit_disk_clip_fraction'],
      'T240_shield_sq_cost':shield['shield_correction_sq_sum_per_env'],
      'T240_reward_mean':shield['world_reward_mean']}
for p in sorted(E.glob('*/V215_HORIZON1000_SUMMARY.json')):
    d=read(p)
    k=p.parent.name
    runs[k]={'variant':k,'algorithm':d['algorithm'],'GPU_1000_completed':True,
      'train_episodes_completed':d['train_episodes_completed'],'critic_updates':d['updates'],
      'T200_saturation_gt_0_99':d['actor_probes']['200']['action_abs_gt_099'],
      'T1000_saturation_gt_0_99':d['actor_probes']['1000']['action_abs_gt_099'],
      'T1000_mean_abs_z':d['actor_probes']['1000']['pretanh_abs_mean'],
      'full_20k_completed':d['full_training_completed']}
comparisons={}
valfiles=sorted(E.glob('paired_val100_*.json'))
def arrays(prefix):
    p=E/('paired_val100_'+prefix+'.json')
    if not p.exists():return None
    d=read(p)
    assert d['episodes']==100 and d['eval_seed']==144044
    return d

for v in valfiles:
    d=read(v)
    key=v.stem.removeprefix('paired_val100_')
    comparisons[key]={'return_mean':d['metrics_mean']['return'],
       'gcs_delivery_pct':d['metrics_mean'].get('gcs_delivery_pct'),
       'team_coverage_pct':d['metrics_mean'].get('team_coverage_pct'),
       'local_target_discovery_pct':d['metrics_mean'].get('local_target_discovery_pct'),
       'gcs_delivered_coverage_pct':d['metrics_mean'].get('gcs_delivered_coverage_pct'),
       'eval_worlds':100,'eval_seed':144044,'standardized_reward_penalty_w':0,
       'mode_matched_to_training':('elliptical' in key or 'gauge' in key or 'control' in key or 'penalty' in key)}
pairs={}
base_pairs=[
 ('penalty_trained_matd3_t1000','control_matd3_t1000'),
 ('elliptical_matd3_t1000','control_matd3_t1000'),
 ('elliptical_matd3_t200','control_matd3_t200'),
 ('gauge_matd3_t200','control_matd3_t200'),
 ('penalty_trained_matd3_t200','control_matd3_t200'),
 ('elliptical_masac_t200','control_masac_t200')
]
for trial,control in base_pairs:
 a,b=arrays(trial),arrays(control)
 if not a or not b:continue
 vals={}
 for metric in ('return','gcs_delivery_pct','team_coverage_pct','local_target_discovery_pct'):
    aa=a['v176_exact_full_evaluation']['episode_records'][metric]
    bb=b['v176_exact_full_evaluation']['episode_records'][metric]
    if len(aa)!=len(bb) or len(aa)!=100:continue
    diff=[float(x)-float(y) for x,y in zip(aa,bb)]
    mean=statistics.mean(diff)
    std=statistics.stdev(diff)
    vals[metric]={'paired_delta_mean':mean,'paired_std':std,
       'paired_95pct_CI_t_approx':[mean-1.984*std/10,mean+1.984*std/10],
       'positive_worlds':sum(x>0 for x in diff),'negative_worlds':sum(x<0 for x in diff),'worlds':100}
 pairs[trial+'__vs__'+control]=vals

p={
 'source_branch':'experiment/v215-environment-action-mapping-serl-audit-20261202',
 'date':'2026-12-02',
 'GPU':'RTX3060_12GB',
 'model_fp32':True,'replay_fp32':True,'lr_actor':.0003,'lr_critic':.0003,'matd3_policy_delay':2,
 'source_original_algorithm_sha256':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135',
 'source_frozen_scenario_sha256':'8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530',
 'scope':'Single seed44, heldout validation 100 worlds seed144044, no 20k episodes or repeated training seeds',
 'val100_penalty_comparison':'All reward penalty w=0 during eval to compare original task Return; only training reward is augmented',
 'all_runs':runs,'val100':comparisons,
 'paired_world_95pct_t_intervals_not_seed_generalization':pairs,
 'projection_gpu':read(E/'REAL_GPU_V215_DECODER_ALIASING_MATRIX.json'),
 'penalty_gpu':read(E/'REAL_GPU_V215_SERL_REWARD_PENALTY_GATE.json'),
}
out=D/'REAL_GPU_RESULT_TABLE.json'
out.write_text(json.dumps(p,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
print('FINAL_REPORT',out,'RUNS',len(runs),'VAL100',len(comparisons),'PAIRS',len(pairs))
for name,vals in pairs.items():
 d=vals['return'];print('PAIR',name,'RETURN',round(d['paired_delta_mean'],5),'95CI',*[round(x,5) for x in d['paired_95pct_CI_t_approx']])
