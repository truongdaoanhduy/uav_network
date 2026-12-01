"""User-facing V207 GPU runner: fail-closed preflight, bounded smoke, or full 11k/20k.

V157 MATD3/MASAC; optional actor-only BatchNorm experiment and actor sharing; B2048 U4 FP32 highest;
Val100 paired and best Test1000. Never modifies canonical losses or environment.
The bounded smoke is not a successful full training, and it may detect collapse.
"""
from __future__ import annotations
import argparse,json,math,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v206_fourway_fp32_val100_plan import HARDWARE,build
from scripts.gpu.v196_cuda_compact_replay import compact_bytes

CANONICAL_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
SCENARIO_SHA='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'

def check_source():
 import hashlib
 expected={ROOT/'uav_network/algorithms/baselines/canonical_continuous.py':CANONICAL_SHA,
           ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml':SCENARIO_SHA}
 for p,sha in expected.items():
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
   raise RuntimeError('Frozen source SHA mismatch: '+str(p))
 return True

def preflight(*,hardware:str,require_gpu:bool):
 x=HARDWARE[hardware]
 import torch
 out={'hardware':hardware,'required_world_device':x['world'],
      'required_learner_device':x['learner'],'expected_replay_bytes':compact_bytes(x['replay'],x['envs'],obs_storage_dtype='fp32'),
      'required_other_memory_reserve_gib':x['reserve'],
      'fp32_matmul_precision_requested':'highest',
      'device_count':torch.cuda.device_count(),
      'source_integrity_sha_pass':check_source(),
      'verified_live_cuda_available':torch.cuda.is_available()}
 required_cards=2 if x['mode']=='dual' else 1
 if not require_gpu:return out
 if not torch.cuda.is_available() or torch.cuda.device_count()<required_cards:
  raise RuntimeError(f'Need {required_cards} real visible CUDA GPUs for {hardware}, found {torch.cuda.device_count()}')
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 for i in range(required_cards):
  prop=torch.cuda.get_device_properties(i)
  out[f'gpu{i}']={'name':prop.name,'memory_gib':prop.total_memory/2**30}
 free,total=torch.cuda.mem_get_info(torch.device(x['learner']))
 out['learner_gpu_free_gib']=free/2**30
 out['replay_plus_reserve_gib']=out['expected_replay_bytes']/2**30+x['reserve']
 out['fp32_matmul_precision_actual']=torch.get_float32_matmul_precision()
 out['allow_tf32_actual']=torch.backends.cuda.matmul.allow_tf32
 if free < out['expected_replay_bytes']+int(x['reserve']*2**30):
  raise MemoryError(f'{hardware}: only {free/2**30:.2f}GiB free on learner GPU, need '
                    f'{out["replay_plus_reserve_gib"]:.2f}GiB (ring+reserve)')
 return out

def validate_bounded(result_path:Path, *, envs:int, steps:int,updates_per_vector_step:int):
 z=json.loads(result_path.read_text())
 errors=[]
 for key,want in [('world_steps',steps),('true_transition_count',steps*envs),
                  ('overflow_checked_steps',steps),('v196_replay_dtype','FP32 observation / FP32 sampled tensor')]:
  if z.get(key)!=want:errors.append(f'{key}: {z.get(key)!r} != {want!r}')
 if int(z.get('updates',0))<=0:errors.append('Optimizer updates never started')
 if z.get('error')!='Training episode goal unmet by max vector steps: 0/'+str(z.get('train_episode_target')):
  errors.append('Exit reason was NOT the expected intentionally bounded stop')
 if z.get('v183_replay_backend')!='cuda_compact_fp32':errors.append('Replay backend drift')
 return {'bounded_dataflow_pass':not errors,'errors':errors,'optimizer_updates':z.get('updates'),
         'run_vector_steps':z.get('world_steps'), 'expected_full_episodes_completed':0,
         'full_training_completed':False,'real_gpu_overflow_checked_steps':z.get('overflow_checked_steps')}

def run(*,hardware:str,algorithm:str,variant:str,episodes:int,mode:str,actor_architecture:str,
        output_dir:Path,acknowledge_collapse_risk:bool=False,smoke_steps:int=240):
 if mode not in ('plan','preflight','smoke','train'):raise ValueError('Unknown run mode')
 if actor_architecture not in ('vanilla','batchnorm'):raise ValueError('Invalid actor architecture')
 if variant not in ('independent','shared'):raise ValueError('Select one actor parameter variant')
 if smoke_steps not in (240,):raise ValueError('Smoke is deliberately fixed at 240 vector steps for post-warmup probe')
 plan=build(hardware=hardware,episodes=episodes,validation_episodes=100,destination=output_dir)
 job=next(x for x in plan['runs'] if x['algorithm']==algorithm and x['actor_parameters']==variant)
 extra=['--v207-actor-batchnorm'] if actor_architecture=='batchnorm' else []
 result={'status':'PENDING','mode':mode,'hardware':hardware,'algorithm':algorithm,'variant':variant,
         'actor_architecture':actor_architecture,'batchnorm_is_experimental_not_vanilla':actor_architecture=='batchnorm',
         'episodes_requested':episodes,'seed':44,'training_completed':False,
         'plan':{key:plan[key] for key in ('envs','batch','updates_per_vector_step','replay_capacity',
              'replay_gib','replay_ratio','validation_episodes','test_episodes')},
         'launcher_command':job['launcher_dryrun_shell'] + (' --v207-actor-batchnorm' if extra else '')}
 output_dir.mkdir(parents=True,exist_ok=True)
 try:
  result['preflight']=preflight(hardware=hardware,require_gpu=mode!='plan')
  if mode=='plan':result['status']='PLAN_ONLY';return result
  if mode=='preflight':result['status']='CUDA_PREFLIGHT_PASS';return result
  if mode=='train':
   if not acknowledge_collapse_risk:
    raise ValueError('BN actor is not proven to avoid collapse. Explicitly acknowledge long training risk.')
   for secret in ('WANDB_API_KEY','HF_TOKEN'):
    if not os.environ.get(secret):raise RuntimeError('Required Kaggle secret missing: '+secret)
   cmd=job['launcher_dryrun_shell']+(' --v207-actor-batchnorm' if extra else '')+' --execute'
   # Launch through the exact parser used by users, no shell command injection:
   import shlex
   argv=shlex.split(cmd)
   with (output_dir/'full_train_console.log').open('w') as sink:
    completed=subprocess.run(argv,cwd=ROOT,stdout=sink,stderr=subprocess.STDOUT,env=os.environ.copy())
   result['launcher_exit_code']=completed.returncode
   if completed.returncode!=0:raise RuntimeError('Full launcher failed; inspect full_train_console.log')
   result['training_completed']=True
   result['status']='FULLFLOW_LAUNCHER_RETURNED_ZERO'
   return result
  # SMOKE: directly invoke the same worker selected by the real launch planner,
  # but explicitly cap to 240 vector steps, no W&B/HF tracking requirements.
  command=job['worker_command_from_actual_parser'].copy()+extra
  edits={'--deferred-actor-every-vector-steps':'100',
         '--deferred-actor-dir':str(output_dir/'actors'),
         '--save-checkpoint':str(output_dir/'model.pt'),
         '--output':str(output_dir/'bounded_result.json')}
  for key,value in edits.items():
   i=command.index(key);command[i+1]=value
  command.extend(['--steps',str(smoke_steps)])
  (output_dir/'bounded_worker_command.json').write_text(json.dumps(command,indent=2)+'\n')
  env=os.environ.copy();env['WANDB_MODE']='disabled'
  env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src')+os.pathsep+env.get('PYTHONPATH','')
  start=time.monotonic()
  with (output_dir/'bounded_smoke_console.log').open('w') as sink:
   proc=subprocess.run(command,cwd=ROOT,stdout=sink,stderr=subprocess.STDOUT,env=env)
  result['elapsed_sec']=round(time.monotonic()-start,3)
  result['worker_exit_code']=proc.returncode
  result['bounded']=validate_bounded(output_dir/'bounded_result.json',envs=plan['envs'],
                                      steps=smoke_steps,updates_per_vector_step=plan['updates_per_vector_step'])
  if proc.returncode!=1 or not result['bounded']['bounded_dataflow_pass']:
   raise RuntimeError('Smoke unexpected failure: inspect bounded_smoke_console.log')
  checkpoint=output_dir/'actors'/'actor_step00000200.pt'
  if not checkpoint.is_file():raise RuntimeError('Missing step200 immutable actor snapshot')
  from scripts.gpu.v206_actor_saturation_probe import evaluate
  diagnostic=evaluate(checkpoint=checkpoint,algorithm=algorithm,
                      world_device=plan['world_gpu'],learner_device=plan['learner_gpu_and_replay'])
  result['actor_saturation_step200']=diagnostic
  frac=diagnostic['action_abs_gt_099']
  jac=diagnostic['tanh_derivative_mean']
  # Severe risk threshold detects partial collapse missed by the older >=95% gate.
  # An early absence of saturation is not a convergence guarantee.
  diagnostic['v207_partial_saturation_warning']=(frac>=0.10 or jac<0.10)
  diagnostic['v207_severe_saturation_warning']=(frac>=0.50 or jac<0.01)
  (output_dir/'actor_step200_saturation.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
  result['policy_collapse_risk_detected']=diagnostic['v207_partial_saturation_warning']
  result['status']='DATAFLOW_PASS_HIGH_SATURATION_WARNING' if diagnostic['v207_severe_saturation_warning'] else (
      'DATAFLOW_PASS_PARTIAL_SATURATION_WARNING' if diagnostic['v207_partial_saturation_warning'] else 'DATAFLOW_PASS_NO_EARLY_SATURATION')
  return result
 finally:
  (output_dir/'v207_job_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--hardware',choices=HARDWARE,default='kaggle_2xt4')
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--variant',choices=('independent','shared'),required=True)
 p.add_argument('--episodes',type=int,choices=(11000,20000),default=20000)
 p.add_argument('--actor-architecture',choices=('vanilla','batchnorm'),default='batchnorm')
 p.add_argument('--mode',choices=('plan','preflight','smoke','train'),default='plan')
 p.add_argument('--output-dir',type=Path,default=Path('/kaggle/working/v207_bn_experiment_outputs') if Path('/kaggle/working').exists() else ROOT/'reports/v207_runtime')
 p.add_argument('--acknowledge-collapse-risk',action='store_true')
 a=p.parse_args()
 try:
  report=run(hardware=a.hardware,algorithm=a.algorithm,variant=a.variant,episodes=a.episodes,
             mode=a.mode,output_dir=a.output_dir/ f'{a.algorithm}_{a.variant}_{a.actor_architecture}_{a.hardware}',
             actor_architecture=a.actor_architecture,
             acknowledge_collapse_risk=a.acknowledge_collapse_risk)
  print(json.dumps(report,indent=2,ensure_ascii=False))
 except Exception as exc:
  print('V207_JOB_FAILED:',repr(exc),file=sys.stderr)
  raise
if __name__=='__main__':main()
