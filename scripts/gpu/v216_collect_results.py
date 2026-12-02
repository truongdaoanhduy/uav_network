#!/usr/bin/env python3
"""Machine-generated V216 evidence matrix, matched heldout paired-world intervals."""
from __future__ import annotations
import json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v216_evidence')
OLD=Path('/workspace/v215_evidence')
D=ROOT/'docs/v216_input_scaling'
D.mkdir(parents=True,exist_ok=True)
def load(p):return json.loads(Path(p).read_text())

RAW_NAMES={'matd3_raw_T240':OLD/'control_matd3_legacy240/V214_VERIFIED_RESULT.json',
    'matd3_raw_T1000':OLD/'control_matd3_1000/V215_HORIZON1000_SUMMARY.json',
    'masac_raw_T240':Path('/workspace/v214_evidence/masac_vanilla_live_critic_shield/V214_VERIFIED_RESULT.json')}
def absraw_summary(name,p):
    v=load(p)
    if 'V215_HORIZON1000' in str(p):
        return dict(name=name,steps=1000,saturation_T1000=v['actor_probes']['1000']['action_abs_gt_099'],
                    pretanh_abs_T1000=v['actor_probes']['1000']['pretanh_abs_mean'],mode='raw')
    return dict(name=name,steps=240,saturation_T200=v['actor_checkpoint_probes']['200']['action_abs_gt_099'],
                pretanh_abs_T200=v['actor_checkpoint_probes']['200']['pretanh_abs_mean'],
                replay_saturation_last=v['critic_action_live_measurements'][-1]['saturation_099'],mode='raw')
runs={k:absraw_summary(k,p) for k,p in RAW_NAMES.items() if p.exists()}
for p in sorted(E.glob('*/V216_GPU_VERIFIED_SUMMARY.json')):
    d=load(p);key=p.parent.name
    if key!='matd3_raw_T240' and not key.endswith('_corrected'):continue
    checkpoints=d['actor_checkpoint_probes']
    runs[key]={'algorithm':d['algorithm'],'mode':d['mode'],'steps':d['steps'],
        'optimizer_updates':d['optimizer_updates'],'train_episodes':d['completed_episodes'],
        'saturation_T200':checkpoints['200']['action_abs_gt_099'],
        'pretanh_abs_T200':checkpoints['200']['pretanh_abs_mean'],
        'replay_saturation_last':d['last_critic_action_grad']['saturation_099'],
        'last_critic_dq1_dz':d['last_critic_action_grad']['dQ1_dz_abs_mean'],
        'last_shield_sq':d['last_world_shield']['shield_correction_sq_sum_per_env']}
    if d['steps']==1000:
        runs[key]['saturation_T1000']=checkpoints['1000']['action_abs_gt_099']
        runs[key]['pretanh_abs_T1000']=checkpoints['1000']['pretanh_abs_mean']

def val(name,source):
    if not source.exists():return None
    d=load(source)
    assert d['val100_completed'] and d['episodes']==100 and d['eval_seed']==144044
    return d
ref={
 'matd3_raw_T200':val('matd3_raw_T200',OLD/'paired_val100_control_matd3_t200.json'),
 'matd3_raw_T1000':val('matd3_raw_T1000',OLD/'paired_val100_control_matd3_t1000.json'),
 'masac_raw_T200':val('masac_raw_T200',OLD/'paired_val100_control_masac_t200.json')
}
for name in ('matd3_centered_T200','matd3_minmax_T200','matd3_centered_T1000','matd3_minmax_T1000','masac_centered_T200'):
    ref[name]=val(name,E/f'val100_{name}.json')
vals={}
for name,d in ref.items():
    if d:
        vals[name]={k:d['metrics_mean'].get(k) for k in ('return','gcs_delivery_pct','team_coverage_pct','local_target_discovery_pct','gcs_delivered_coverage_pct','safety_failed')}
pairs={}
for n,ctrl in (
 ('matd3_centered_T200','matd3_raw_T200'),
 ('matd3_minmax_T200','matd3_raw_T200'),
 ('matd3_centered_T1000','matd3_raw_T1000'),
 ('matd3_minmax_T1000','matd3_raw_T1000'),
 ('masac_centered_T200','masac_raw_T200')):
    a,b=ref.get(n),ref.get(ctrl)
    if not (a and b):continue
    metrics={}
    for key in ('return','gcs_delivery_pct','team_coverage_pct','local_target_discovery_pct'):
        aa=a['v176_exact_full_evaluation']['episode_records'][key]
        bb=b['v176_exact_full_evaluation']['episode_records'][key]
        assert len(aa)==len(bb)==100
        deltas=[float(x)-float(y) for x,y in zip(aa,bb)]
        mean=statistics.mean(deltas)
        std=statistics.stdev(deltas)
        metrics[key]={'mean_paired_diff':mean,'approx_95pct_tCI_worlds':[mean-1.984*std/10,mean+1.984*std/10],
                      'n_worlds':100,'positive_worlds':sum(x>0 for x in deltas),
                      'negative_worlds':sum(x<0 for x in deltas)}
    pairs[n+' vs '+ctrl]=metrics
range_data=load(E/'REAL_GPU_OBSERVATION_RANGE_64W_49STEPS.json')
out=dict(date='2026-12-02',experiment='V216 fixed semantic [-1,1] preprocessing',
    GPU='Vast NVIDIA RTX3060 12GB',training_seed=44,eval_seed=144044,fp32=True,
    pure_original_algorithm=True,matd3_policy_delay=2,actor_critic_lr=0.0003,
    obs_dim=553,raw_actor_baseline_frozen=True,scenario_frozen=True,
    full20k_training_done=False,seed_generalization_not_proven=True,
    range_audit=range_data,runs=runs,validation=vals,paired_CI_worlds_single_train_seed=pairs,
    note='Intervals over 100 held-out worlds for one training seed, not 5-10 independent training seeds')
p=D/'REAL_GPU_RESULTS_AND_PAIRED_VAL100.json'
p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('V216_VERIFIED_ANALYSIS',p,'runs',len(runs),'vals',len(vals),'pairs',len(pairs))
for name,v in pairs.items():
    print(name,'return_delta',round(v['return']['mean_paired_diff'],4),'CI',*[round(x,4) for x in v['return']['approx_95pct_tCI_worlds']])
