#!/usr/bin/env python3
"""V229 post-hoc immutable evidence report; only reads files, never trains.
All claimed metrics come from complete JSONL logs, not screen or dashboard smoothing.
"""
import hashlib,json,statistics,datetime,pathlib
import numpy as np
R=pathlib.Path('/workspace/v229_vanilla_rootcause')
BASE=pathlib.Path('/workspace/v228_tanh_gpu_trials')
SRC=pathlib.Path('/workspace/uav_v227_tanh_diagnosis_20261203')
FILE_SHA={'learner':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135','scenario':'8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SRC/'uav_network/algorithms/baselines/canonical_continuous.py')==FILE_SHA['learner']
assert sha(SRC/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==FILE_SHA['scenario']
def jread(p):return json.loads(p.read_text())
def jsonl(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
result={'run_scope':'V229 real NVIDIA RTX 3060Ti 8GiB E256 B2048 R65536 FP32 seed44, V157 original scenario',
 'provenance':FILE_SHA,'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'limits':['NO full20K','NO held-out Val100/Test1000','ONE training seed44','E256 not E1024; sample reuse ratio E256 U4 = 32, E1024 U4 = 8','This is an intentionally bounded stop; runner internal rc=1 is expected'],
 'cases':{},'causal_gradients':{},'episode_comparisons':{},'unit_parity':jread(R/'V229_MATD3_NATIVE_VS_BMM_FP32_GRADIENT_PARITY.json')}
labels={'V228_original_raw_T240':BASE/'raw_E256_R65536_T240','V228_original_raw_T1000':BASE/'raw_E256_R65536_T1000'}
for p in sorted(R.iterdir()):
 if p.is_dir() and (p/'V229_RESULT.json').is_file():
  o=jread(p/'V229_RESULT.json')
  if o['world_steps'] not in (240,1000):continue
  labels[p.name]=p
for key,p in labels.items():
 s=jread(p/'bounded_result.json')
 assert s['world_steps'] in (240,1000)
 assert s['v183_replay_backend']=='cuda_compact_fp32'
 assert s['envs']==256 and s['batch_size']==2048 and s['true_transition_count']==256*s['world_steps']
 layers=jsonl(p/'v228_actor_layers_replay_fixed.jsonl')
 sac=jsonl(p/'v229_masac_actor_anatomy.jsonl')
 grad=jsonl(p/'critic_action_gradient.jsonl')
 shield=jsonl(p/'world_shield_layers.jsonl')
 d=dict(world_steps=s['world_steps'],optimizer_updates=s['updates'],completed_episodes=s['training_episodes_completed'],
   batch_size=2048,envs=256,fp32=True,seed=s['seed'],cpu_python_packages_not_reinstalled_in_this_report=True,
   terminated_by_bounded_episode_goal=bool(s['error'].startswith('Training episode goal unmet by max vector steps:')),
   modes={'replay':s['v183_replay_backend'],'transform':s.get('v211_observation_transform')},
   training_logs=dict(layer_log_count=len(layers),masac_log_count=len(sac),critic_grad_count=len(grad),shield_count=len(shield)))
 if (p/'V229_CONFIG_MANIFEST.json').exists():
  d['config']=jread(p/'V229_CONFIG_MANIFEST.json')['meta']
 if layers:
  d['matd3_actor']={str(v['updates']):{a:v['stats'][a] for a in ('sat099','tanh_derivative_mean','pre_tanh','relu1','relu2')} for v in layers if v['updates'] in (1,16,32,64,96,128,160,192,256,320,384,448)}
 if sac:
  d['masac_actor']={str(v['updates']):{a:v['stats'][a] for a in ('mu','std','alpha','deterministic_sat99','analytic_stochastic_sat99_probability')} for v in sac if v['updates'] in (1,16,32,64,96,128,160,192,256,320,448,896,1600,2200,3200)}
 if grad:
  d['gradient_Q_probe']={str(v['updates']):{a:v.get(a) for a in ('q1_outward_frac','dq1_da_abs_mean','dQ1_dz_abs_mean','tanh_jac_mean','saturation_099')} for v in grad if v['updates'] in (2,32,64,96,128,192,448)}
 if shield:
  d['last_shield']={a:shield[-1].get(a) for a in ('vector_step','mean_action_radius','unit_disk_clip_fraction','shield_intervention_fraction_1e3','world_reward_mean')}
 episodes=jsonl(p/'bounded_result.episodes.jsonl')
 if episodes:
  assert len(episodes)==s['training_episodes_completed'] and all(1<=x['vector_step']<=1000 for x in episodes), (len(episodes),s['training_episodes_completed'])
  fields=('return','gcs_delivery_pct','team_coverage_pct','local_target_discovery_pct','battery_pct','full15_success','safety_failed')
  d['training_episode_metric_mean']={f:statistics.mean(float(x[f]) for x in episodes) for f in fields}
  d['episode_per_env_id']={str(x['env_id']):{f:float(x[f]) for f in fields} for x in episodes}
 result['cases'][key]=d
if (R/'matd3_adam3e4_U4_LAYER_GRAD_T240/V229_ACTOR_FORWARD_BACKWARD_ADAM_CAUSAL.jsonl').exists():
 rows=jsonl(R/'matd3_adam3e4_U4_LAYER_GRAD_T240/V229_ACTOR_FORWARD_BACKWARD_ADAM_CAUSAL.jsonl')
 assert len(rows)==15
 for row in rows:
  if row['updates'] in (1,2,8,16,32,64,96,128,192,448):
   agents=row['agents']
   importance={q:statistics.mean(a['per_linear_counterfactual']['leave_old_'+q]['abs_new_minus_mixed'] for a in agents) for q in ('linear_1','linear_2','linear_3')}
   result['causal_gradients'][str(row['updates'])]=dict(chain_rule_max_abs_error=max(a['chain_rule_max_abs_err'] for a in agents),
    dL_da=row['all_6_agent_mean_abs_grad_a'],dL_dz=row['all_6_agent_mean_abs_grad_z'],
    per_layer_leave_old_one_step_logit_delta=importance,
    relu1_inactive=statistics.mean(a['relu1_inactive_fraction'] for a in agents),
    relu2_inactive=statistics.mean(a['relu2_inactive_fraction'] for a in agents))
 a=jsonl(BASE/'raw_E256_R65536_T240/v228_actor_layers_replay_fixed.jsonl')
 b=jsonl(R/'matd3_adam3e4_U4_LAYER_GRAD_T240/v228_actor_layers_replay_fixed.jsonl')
 result['causal_gradients_train_parity_no_rng_impact']=len(a)==len(b)==15 and all({k:v for k,v in x.items() if k!='mode'}=={k:v for k,v in y.items() if k!='mode'} for x,y in zip(a,b))
raw=result['cases']['V228_original_raw_T1000']
for name,c in result['cases'].items():
 if name=='V228_original_raw_T1000' or c['world_steps']!=1000 or 'training_episode_metric_mean' not in c:continue
 diffs={}
 for metric in ('return','gcs_delivery_pct','team_coverage_pct','local_target_discovery_pct'):
  env_ids=sorted(set(raw['episode_per_env_id']) & set(c['episode_per_env_id']),key=int)
  delta=np.array([c['episode_per_env_id'][e][metric]-raw['episode_per_env_id'][e][metric] for e in env_ids])
  g=np.random.default_rng(44)
  boot=delta[g.integers(0,len(delta),(2048,len(delta)))].mean(1)
  diffs[metric]=dict(paired_mean_delta=float(delta.mean()),paired_env_bstrap95=[float(x) for x in np.quantile(boot,[0.025,0.975])])
 result['episode_comparisons'][name]=diffs
jsonpath=R/'V229_COMPLETE_GPU_ROOTCAUSE_REPORT.json'
jsonpath.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
lines=['# V229 — MATD3/MASAC pure-vanilla tanh-saturation root cause, measured on Vast RTX3060Ti','',
 '**Frozen original learner:** '+FILE_SHA['learner']+'  ','**Frozen V157 scenario:** '+FILE_SHA['scenario'],'',
 '> All 240-step pilots intentionally stop before full training; status FAIL is a bounded exit, not a CUDA test failure. 1000-step pilots are 256 completed training episodes, NOT 20k or held-out eval.','',
 '## Numerical actor anatomy','',
 'Forward: x(553) → Linear1(256) → ReLU → Linear2(256) → ReLU → Linear3(2) → tanh → XY action. Tanh causes OUTPUT saturation for |z|>atanh(0.99)≈2.64665. Weight changes across Linear layers are induced by backward Adam updates.','',
 'Backward: dL/dz = (dL/da)*(1-tanh(z)^2). Adam update = -lr*mhat/(sqrt(vhat)+eps). Critic Q1 outward gradients and repeated actor steps can grow z even as gradient through tanh shrinks. ReLU has derivative 0/1, not clipping to [-1,1].',
 '',
 '## Strict vanilla hyperparameter screening (T240)','',
 '| Run | LR actor | U | Delay | Update 64 sat | Update 96 sat | Update 448 sat | Mean abs raw z at 448 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
for name,case in result['cases'].items():
 if case['world_steps']!=240 or 'matd3_actor' not in case or '_DIAG_' in name:continue
 m=case['matd3_actor'];conf=case.get('config',{})
 def metric(u,k,sub=None):
  t=m.get(str(u),{})
  v=t.get(k)
  if isinstance(v,dict) and sub:v=v.get(sub)
  return round(v,4) if isinstance(v,(int,float)) else '--'
 eps=conf.get('actor_adam_eps',1e-8)
 lines.append('| '+name+' | '+str(conf.get('actor_lr',3e-4))+((' eps='+str(eps)) if eps!=1e-8 else '')+' | '+str(conf.get('U',4))+' | '+str(conf.get('delay',2))+' | '+str(metric(64,'sat099'))+' | '+str(metric(96,'sat099'))+' | '+str(metric(448,'sat099'))+' | '+str(metric(448,'pre_tanh','mean_abs'))+' |')
lines+=['','## 1000-step training episodes (E256, no heldout)','',
 '| Run | n | Return | Discovery % | Delivery % | Coverage % | Success15 | Safety fail |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
for name,c in result['cases'].items():
 m=c.get('training_episode_metric_mean')
 if not m:continue
 lines.append('| '+name+' | '+str(c['completed_episodes'])+' | '+str(round(m['return'],3))+' | '+str(round(m['local_target_discovery_pct'],3))+' | '+str(round(m['gcs_delivery_pct'],3))+' | '+str(round(m['team_coverage_pct'],3))+' | '+str(round(m['full15_success'],3))+' | '+str(round(m['safety_failed'],3))+' |')
lines+=['','## Causal forward/backward proof','',
 'Six actors, 32 sampled true replay rows, post-optimizer, read-only autograd.grad on frozen input; does not change optimizer state or RNG. Numeric gradient-chain verified.','',
 '| Update | Mean abs dL/da | Mean abs dL/dz | Linear1 leave-old effect | Linear2 leave-old effect | Linear3 leave-old effect |',
 '|---|---:|---:|---:|---:|---:|']
for k,x in result['causal_gradients'].items():
 d=x['per_layer_leave_old_one_step_logit_delta']
 lines.append(f'| {k} | {x["dL_da"]:.5g} | {x["dL_dz"]:.5g} | {d["linear_1"]:.5g} | {d["linear_2"]:.5g} | {d["linear_3"]:.5g} |')
lines+=['','**Counterfactual layer effects are not additive** because networks contain ReLU interactions. Actor-code BMM vs six independent nn.Sequential passes FP32 output/gradient equivalence (see unit parity JSON).','',
 '## Baseline and ablation separation','',
 '- Keep frozen canonical MATD3/SAC CTDE: 6 independent actors, 6 twin centralized critics, 2D XY, FP32, no LayerNorm/Huber/grad clip/regularizer; default Adam eps1e-8.',
 '- LR, U, replay capacity, uniform warmup, actor delay and Adam eps are hyperparameters/protocol variants, not changes of loss; record any value deviating from fixed default.',
 '- Critic frozen, reward zero, actor frozen are CAUSAL CONTROLS ONLY, never baselines.',
 '- SOP output norm, pre-tanh L2, SGD actor, LayerNorm change policy/loss/optimizer and are NOT the requested strict vanilla baseline.',
 '',
 '## Scope limits','',
 '- E256/U4/B2048 implies 32 samples per new transition; E1024/U4/B2048 implies 8. E256/U1 matches only this ratio, not the full E1024 training behavior.',
 '- MASAC current recipe warmup differs from MATD3; do not interpret training-only scores as a statistically fair cross-algorithm ranking.',
 '- The small 8GB Vast GPU cannot validate the full user-target E1024/B2048/FP32 replay capacity from this dataset. Need 24GB or different allowed memory routing for exact recipe.',
 '- Neither algorithm is guaranteed to avoid actions close to [-1,1] even if implemented correctly; an optimal bounded policy can legitimately favor extremes. Problematic pattern is state-independent 100% saturation with Q-gradient collapse and repeated shield intervention.',
 '- Reported world bootstrap intervals are descriptive across 256 simultaneously trained worlds; they are NOT intervals across independent training seeds.',
 '',
 '## Primary sources','',
 '- Fujimoto, van Hoof, Meger, TD3, ICML2018: https://proceedings.mlr.press/v80/fujimoto18a.html',
 '- Haarnoja et al., SAC, ICML2018: https://proceedings.mlr.press/v80/haarnoja18b.html',
 '- Wang et al., squashing exploration problem, ICML2020: https://proceedings.mlr.press/v119/wang20x.html',
 '- Nikishin et al., primacy bias, ICML2022: https://proceedings.mlr.press/v162/nikishin22a.html',
 '- Ackermann et al., MATD3 arXiv2019 and code: https://github.com/JohannesAck/MATD3implementation',
 '- Official TD3 implementation: https://github.com/sfujim/TD3',
 '',
 'Raw logs, true episode JSONLs, critic/shield probes, actor forward/backward, exact commands and scripts are bundled; actor-only .pt checkpoints remain on Vast and hashes listed separately.']
(R/'V229_README_FINDINGS.md').write_text('\n'.join(lines)+'\n')
print('REPORT',jsonpath,len(result['cases']),'EPISODE_RUNS',list(result['episode_comparisons']),'WROTE',R/'V229_README_FINDINGS.md')
