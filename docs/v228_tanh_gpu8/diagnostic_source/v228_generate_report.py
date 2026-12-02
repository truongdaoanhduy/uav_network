#!/usr/bin/env python3
"""Build provenance-preserving V228 report from actual checked CUDA evidence.
No missing run is inferred. No external network used. No checkpoint tensor code writes.
"""
import json,hashlib,pathlib,subprocess,datetime,os,statistics
ROOT=pathlib.Path('/workspace/v228_tanh_gpu_trials')
REPO=pathlib.Path('/workspace/uav_v227_tanh_diagnosis_20261203')
RUNS={
 'raw_t240':'raw_E256_R65536_T240',
 'center_t240':'reference_center_E256_R65536_T240',
 'sop_t240':'sop_td3_plus_E256_R65536_T240',
 'preg_t240':'preg_ackermann_E256_R65536_T240',
 'sgd_t240':'actor_sgd_E256_R65536_T240',
 'raw_t1000':'raw_E256_R65536_T1000',
 'sop_t1000':'sop_td3_plus_E256_R65536_T1000',
 'preg_t1000':'preg_ackermann_E256_R65536_T1000',
}
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def clean(x):
 if isinstance(x,float):return round(x,7)
 return x
expected={
 'learner':'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135',
 'scenario':'8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'}
assert sha(REPO/'uav_network/algorithms/baselines/canonical_continuous.py')==expected['learner']
assert sha(REPO/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==expected['scenario']
report={'source_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
        'frozen_sha256':expected,'date_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'hardware':'NVIDIA RTX 3060 Ti 8GiB 1 GPU','software':'Python3.10.22 torch2.7.1+cu118 NVIDIA Warp1.18.0+cu12',
        'experiment_config':'E256 B2048 U4 FP32 replay65536 lr3e-4 seed44 first128 vectors uniform warmup, MATD3 independent actor critic',
        'limitations':'240-vector run no completed episode, 1000-vector=256 episodes no held-out Val/Test, 1 seed. E256 produces replay sample ratio32 vs production E1024 ratio8.',
        'runs':{}}
gpu_eval_file=ROOT/'v228_verified_checkpoint_firstobs_gpu.json'
gpu_eval=read(gpu_eval_file)['cases'] if gpu_eval_file.exists() else {}
for k,v in RUNS.items():
 p=ROOT/v
 if not (p/'v228_result.json').exists():
  report['runs'][k]={'missing':True}
  continue
 j=read(p/'v228_result.json')
 result=read(p/'bounded_result.json')
 assert result['world_steps'] in (240,1000) and result['updates']>0
 assert result['v183_replay_backend']=='cuda_compact_fp32'
 assert result['true_transition_count']==result['world_steps']*256
 layer=[json.loads(ln) for ln in (p/'v228_actor_layers_replay_fixed.jsonl').read_text().splitlines()]
 grad=[json.loads(ln) for ln in (p/'critic_action_gradient.jsonl').read_text().splitlines()]
 shield=[json.loads(ln) for ln in (p/'world_shield_layers.jsonl').read_text().splitlines()]
 m={}
 for u in (1,16,32,64,96,128,160,192,256,320,384,448):
  x=next((r for r in layer if r['updates']==u),None)
  if x:
   a=x['stats']
   m[str(u)]={'relu1':a['relu1']['mean_abs'],'relu2':a['relu2']['mean_abs'],
     'raw_logit_abs':a['pre_tanh']['mean_abs'],'action_sat099':a['sat099'],
     'actor_grad_max_l2':max(a['actor_grads_l2']),
     **({'sop_raw_logit_sat099':a['raw_sat099'],'sop_effective_logit_abs':a['effective_pre_tanh_mean_abs']} if 'raw_sat099' in a else {})}
 snap={x.name:sha(x) for x in (p/'actors').glob('*.pt')}
 row={'status':'bounded_partial_expected_exit','worker_exit':j['worker_exit_code'],'steps':result['world_steps'],
      'optimizer_updates':result['updates'],'completed_episodes':result['training_episodes_completed'],
      'true_transitions':result['true_transition_count'],'intervention':k.split('_t')[0],
      'per_layer_by_optimizer_update':m,
      'final_raw_gradient_probe':{q:clean(grad[-1].get(q)) for q in ('updates','q1_outward_frac','dq1_da_abs_mean','dQ1_dz_abs_mean','tanh_jac_mean','saturation_099')},
      'last_shield':{q:clean(shield[-1].get(q)) for q in ('vector_step','mean_action_radius','shield_intervention_fraction_1e3','world_reward_mean')},
      'checkpoints_sha256':snap,'logs_count':{'gradient':len(grad),'shield':len(shield),'layers':len(layer)},
      'valid_gpu_eval64':gpu_eval.get({'raw_t240':'raw','center_t240':'reference_center','sop_t240':'sop_td3_plus','preg_t240':'preg','sgd_t240':'actor_sgd','raw_t1000':'raw_t1000','sop_t1000':'sop_td3_plus_t1000','preg_t1000':'preg_t1000'}[k]),'command_sha256':sha(p/'exact_run_manifest.json'),
      'duration_seconds':j.get('seconds')}
 if k.startswith('sop'):
  row['CRITICAL_EVAL_WARNING']='Stock ActorOnlyCheckpoint policy_actions() omits SOP normalization. Must restore z/max(1,mean|z|) at evaluation. V214 raw-logit saturation_099 is unnormalized and not actual action saturation.'
 report['runs'][k]=row
 out=json.dumps(report,indent=2,ensure_ascii=False)+'\n'
(ROOT/'V228_COMPARISON_EVIDENCE.json').write_text(out)
lines=['# V228 — Live RTX3060Ti actor tanh saturation forensics (2026-12-03)',
       '',f'Commit \\x60{report["source_commit"]}\\x60; frozen learner and scenario hashes verified.',
       '',
       '**Study type:** Real GPU bounded pilots; no 20,000 completed episodes or held-out Val100/Test1000. E256/B2048/U4/R65536 CUDA FP32 with fixed seed44. No changes to baseline learner or V157 YAML.',
       '',
       '| Run | Vector steps | Completed episodes | Update 64 saturation | Update 96 saturation | Update 448 saturation | Update 448 mean raw-logit abs |',
       '|---|---:|---:|---:|---:|---:|---:|']
for k,row in report['runs'].items():
 if row.get('missing'):continue
 m=row['per_layer_by_optimizer_update']
 def val(u,key):return f'{m.get(str(u),{}).get(key, float("nan")):.4f}'
 lines.append(f'| {k} | {row["steps"]} | {row["completed_episodes"]} | {val(64,"action_sat099")} | {val(96,"action_sat099")} | {val(448,"action_sat099")} | {val(448,"raw_logit_abs")} |')
lines+=['','## Mechanisms verified','',
        'Raw actor logit growth starts in the first ReLU layer, amplifies in second, with actor/critic feedback making tanh saturate. Raw actor saturation is 100% by update96 in E256 pilot. Input magnitude is constant for the fixed replay minibatch across model updates.',
        'Reference-centering of DS unknown block delays but fails to prevent saturation by update160.',
        'Output normalization z_eff=z/max(1,mean(abs(z),action_dim)) from Wang et al ICML2020 (TD3+) bounds actual tanh action to tanh(2) for XY, so the 0% saturation here is structural, not proof of useful policy.',
        'Pre-tanh L2 from Ackermann MATD3 code reduces saturation but does not eliminate it.',
        'Actor SGD replacing Adam at the same LR can arrest the numerical drift but also may prevent useful policy improvement.',
        '',
        '## Critical eval integration defect',
        '',
        'The stock actor-only checkpoint stores unnormalized actors and its evaluation function directly applies tanh(actor(obs)). Therefore, using the stock eval pipeline on SOP-trained checkpoints is WRONG. Explicit SOP-aware evaluator is in v228_eval64_checkpoint_policy_aware.py. Do not count Vanilla Val100 for SOP until patched in a separated experimental eval pipeline and backed by actual complete trajectories.',
        '',
        '## Papers / primary sources','',
        '- Wang, Wu, Vuong, Ross, ICML2020: https://proceedings.mlr.press/v119/wang20x.html',
        '- Fujimoto et al., ICML2018 TD3: https://proceedings.mlr.press/v80/fujimoto18a.html',
        '- Official TD3 actor: https://github.com/sfujim/TD3/blob/master/TD3.py',
        '- Original MATD3 research source: https://github.com/JohannesAck/MATD3implementation',
        '',
        '## Replication',
        '',
        'Source Python scripts stored in scripts/ of the evidence archive, not substituted for the locked repository. Tensor checkpoints remain on Vast machine in individual run actor directories (hashes in JSON report).',
        'All text JSONL probes, optimizer, reward logs, command manifests, safety logs and raw summaries preserved in evidence archive.',
        '',
        '**Caveat:** Checkpoint-only SAT0, especially with SOP or SGD, is insufficient to establish Discovery/Delivery/Coverage/Return or Q1 paper quality. Need 5–10 seeds and paired held-out evaluation.',
        '']
(ROOT/'V228_RESEARCH_FINDINGS.md').write_text('\n'.join(lines).replace('\\x60','`'))
print('REPORT_BUILT',len(report['runs']),[(k,v.get('completed_episodes')) for k,v in report['runs'].items()])
print('JSON_BYTES',(ROOT/'V228_COMPARISON_EVIDENCE.json').stat().st_size)
