#!/usr/bin/env python3
"""V217 source-generated final numerical evidence from actual RTX3060 GPU artifacts."""
from __future__ import annotations
import json,math,hashlib,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
E=Path('/workspace/v217_evidence')
D=ROOT/'docs/v217_action_gradient_acceleration_shield'
D.mkdir(parents=True,exist_ok=True)
def load(p):return json.loads(Path(p).read_text())
SRC=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
SC=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
assert hashlib.sha256(SRC.read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
assert hashlib.sha256(SC.read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
physics=load(E/'REAL_GPU_PHYSICS_3_STAGE_PAIRED_16W.json')
mult=load(E/'REAL_GPU_12STEP_MATCHED_ACTION_RETURN.json')
paths={
 'MATD3_raw':E/'matd3_vanilla_true_q_null_probe_240',
 'MASAC_raw':E/'masac_raw_true_q_null_probe_240',
 'MATD3_semantic_centered':E/'matd3_centered_true_q_null_probe_240',
}
by_alg={}
def tensor_parity(a,b):
    eq={}
    for t in (0,100,200):
        x=torch.load(a/f'actors/actor_step{t:08d}.pt',map_location='cpu',weights_only=True)['actors']
        y=torch.load(b/f'actors/actor_step{t:08d}.pt',map_location='cpu',weights_only=True)['actors']
        eq[str(t)]=all(torch.equal(v,y[k]) for k,v in x.items())
    for f in ('bounded_result.optimizer.jsonl','bounded_result.reward.jsonl'):
        eq[f]=(a/f).read_bytes()==(b/f).read_bytes()
    assert all(eq.values()),eq
    return eq
controls={
 'MATD3_raw':Path('/workspace/v216_evidence/matd3_raw_T240'),
 'MASAC_raw':Path('/workspace/v214_evidence/masac_vanilla_live_critic_shield'),
 'MATD3_semantic_centered':Path('/workspace/v216_evidence/matd3_semantic_centered_T240_corrected'),
}
for label,p in paths.items():
    run=load(p/'V217_REAL_GPU_VERIFIED.json')
    rows=[loadrow for loadrow in (json.loads(s) for s in (p/'V217_TRAINED_CRITIC_NULL_GRADIENT.jsonl').read_text().splitlines())]
    assert len(rows)==9 and rows[-1]['updates']==448
    assert run['FP32'] and run['updates']==452 and run['steps']==240
    by_alg[label]={
        'algorithm':run['algorithm'],'input_mode':run['mode'],
        'updates':run['updates'],'vector_steps':run['steps'],
        'final_critic_action_null_probe':{
          k:rows[-1][k] for k in ('q1_equiv_abs_mean','q2_equiv_abs_mean',
                 'q1_radial_gradient_abs_mean','autograd_vs_central_fd_mae',
                 'onpolicy_null_fraction_mean','onpolicy_q1_noninvariance_abs_mean')},
        'training_checkpoints_exact_tensor_parity_and_optimization_log_byte_parity':tensor_parity(p,controls[label]),
        'update_progression':[{k:row[k] for k in ('updates','q1_equiv_abs_mean',
            'q1_radial_gradient_abs_mean','onpolicy_null_fraction_mean',
            'onpolicy_q1_noninvariance_abs_mean')} for row in rows]
    }
witnesses={}
for context,pairs in physics['results'].items():
    witnesses[context]={}
    for name,p in pairs.items():
        witnesses[context][name]={
           'desired_velocity_delta_mps':p['decoded_velocity_delta_mps'],
           'candidate_equal_fraction':p['candidate_stage']['equal_fraction_tol1e5'],
           'safe_equal_fraction':p['shielded_stage']['equal_fraction_tol1e5'],
           'shield_additional_alias_fraction':p['shield_only_alias_fraction'],
           'reward_max_abs_delta':p['reward_max_abs_diff'],
        }
assert witnesses['initial_zero_or_low_velocity']['acceleration_inside_disk_same_ray']['candidate_equal_fraction']==1.
assert witnesses['initial_zero_or_low_velocity']['unit_disk_outer_radial_alias']['candidate_equal_fraction']==1.
assert mult['results']['disk_radial_exact_alias']['discounted_return_abs_diff_max']==0
assert mult['results']['acceleration_exact_alias_initial']['discounted_return_abs_diff_max']==0
r0=5/15
geometric_area_plateau=1-math.pi*r0*r0/4
o=dict(schema='V217_PHY_Q_GRADIENT_CAUSAL_AUDIT',
   date='2026-12-02',hardware='NVIDIA RTX3060 12GiB real CUDA',
   baseline_algorithm_SHA256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
   frozen_V157_scenario_SHA256=hashlib.sha256(SC.read_bytes()).hexdigest(),
   FP32_full=True, actor_critic_LR=3e-4, MATD3_delay=2, E=1024,B=2048,U=4,seed=44,
   real_gpu_critic_live_replay_updates=452,training_episodes_completed=0,
   full_training_20k=False,new_val100=False,
   acceleration_threshold={
      'previous_velocity_mps':0,'vmax_mps':15,'amax_mps2':5,'dt_seconds':1,
      'normalized_action_radius_plateau_threshold':r0,
      'square_fraction_with_radially_saturated_acceleration':geometric_area_plateau,
      'status':'Analytic geometry at EXACT zero velocity, NOT observed 91.27% action frequency; angles still matter'},
   physically_real_paired_16worlds_9pairs_3contexts=witnesses,
   actual_12step_matched_returns={k:dict(discounted_return_max_delta=v['discounted_return_abs_diff_max'],
      position_max_delta=max(row['position_maxdiff'] for row in v['records']),
      obs_max_delta=max(row['obs_maxdiff'] for row in v['records']))
      for k,v in mult['results'].items()},
   trained_critic=by_alg,
   interpretation={
      'confirmed':'Many-to-one action-to-physical movement/reward map due to disk projection, acceleration cap, and in isolated cases shield; trained critic violates exact physically equivalent action invariance; autograd agrees with numerical finite difference on that approximator.',
      'unproven':'This mismatch is unique root cause of saturation or lower policy return; quantitative full-state Q^pi action-gradient ground truth is not computed.',
      'decision':'No change to original algorithms/scenario; do not promote experimental action mapping without matched seed Val100 or long training.'
   })
p=D/'REAL_GPU_V217_SUMMARY.json'
p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
print('V217_REAL_GPU_SUMMARY_PASS',p,'Qprobes',len(by_alg),'physical pairs',sum(len(x) for x in witnesses.values()),'state matched multistep',len(mult['results']))
for alg,x in by_alg.items():
 m=x['final_critic_action_null_probe']
 print(alg,'Q1_null_err',round(m['q1_equiv_abs_mean'],6),
       'grad_abs',round(m['q1_radial_gradient_abs_mean'],6),
       'FD_MAE',round(m['autograd_vs_central_fd_mae'],8),
       'actor_action_null_frac',round(m['onpolicy_null_fraction_mean'],4))
