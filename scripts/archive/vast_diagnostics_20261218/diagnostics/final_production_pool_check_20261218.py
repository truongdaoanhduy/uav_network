"""Production pool allocation and two actual checkpoint cohorts, sequential GPU phases."""
from pathlib import Path
import sys,os,json,time,subprocess
ROOT=Path('/root/uav-v421-canonical-a2fa211')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/final-production-pool-20261218-r2')
OUT.mkdir(exist_ok=False)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
# No parent CUDA context before the worker process exits.
from baselines_clean.v419_actor_bank import read_bank
from scripts.eval_pool4000.coordinator import evaluation_source_digest,verify_worker
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
from scripts.eval_pool4000.numeric_comparison_v421 import compare_evaluations
env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path[:3])}
train_dir=OUT/'short_train'
train_args=['baselines_clean/unified_e2e_train_eval_2xt4.py','--mode','single_gpu',
 '--device','cuda:0','--algo','matd3','--seed','44','--tau','0.01',
 '--num-envs','2','--replay-capacity','32','--boundary-capacity','0',
 '--batch-size','4','--utd','4','--outer-steps','8','--warmup-outer-steps','2',
 '--horizon','1000','--obs-dim','91','--cont-dim','5','--disc-dim','8',
 '--contact-rule','v421_closed','--eval-envs','0','--eval-interval','0',
 '--log-interval','2','--checkpoint-dir',str(train_dir),'--actor-snapshot-every','150',
 '--training-fig10-metrics']
print('START_SHORT_TRAIN_FOR_PRODUCTION_BANK',flush=True)
with (OUT/'train.log').open('w') as log:
 code=subprocess.call([sys.executable,*train_args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
if code:raise RuntimeError('Short-train fixture failed')
bank_dir=train_dir/'actor_bank'
bank=read_bank(bank_dir);snaps=bank['snapshots']
assert len(snaps)==2 and [s['vector_step'] for s in snaps]==[0,8] and bank['stride']==150
request=dict(bank=bank,jobs=[dict(snapshot=s,bank_dir=str(bank_dir),origin='actor150_plot') for s in snaps],
 seed=1000000044,evaluation_source_digest=evaluation_source_digest(),device='cuda:0',
 allocated_envs=4000,cohort_size=100,seed_bank_dir=str(OUT/'case_banks'),seed_protocol=PROTOCOL)
(OUT/'request.json').write_text(json.dumps(request,indent=2))
started=time.monotonic()
print('START_PRODUCTION_POOL',flush=True)
with (OUT/'worker.log').open('w') as log:
 result=subprocess.run([sys.executable,'-m','scripts.eval_pool4000.worker','--request',str(OUT/'request.json'),'--output',str(OUT/'worker.json')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:raise RuntimeError('Pool worker failed: '+str(result.returncode))
worker=json.loads((OUT/'worker.json').read_text())
verify_worker(worker,request)
print('POOL_DONE',json.dumps({k:v for k,v in worker.items() if k!='results'}),flush=True)
# Pool process has exited; the independent reference can now own the GPU.
from scripts.v419_deferred_val100_test1000 import _eval_snapshot
records=[]
for slot,snapshot in enumerate(snaps):
 if slot==0:
  print('START_REFERENCE',slot,flush=True)
  reference=_eval_snapshot(bank=bank,snapshot=snapshot,bank_dir=bank_dir,device='cuda:0',eval_episodes=100,
   base_seed=1000000044,seed_protocol=PROTOCOL,batch_envs=100)
 else:
  print('START_REFERENCE',slot,flush=True)
  reference=_eval_snapshot(bank=bank,snapshot=snapshot,bank_dir=bank_dir,device='cuda:0',eval_episodes=100,
   base_seed=1000000044,seed_protocol=PROTOCOL,batch_envs=100)
 (OUT/f'reference_slot{slot}.json').write_text(json.dumps(reference,indent=2,allow_nan=False))
 report=compare_evaluations(worker['results'][slot],reference)
 (OUT/f'comparison_slot{slot}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 row=dict(slot=slot,vector_step=snapshot['vector_step'],actor_sha256=snapshot['sha256'],passed=report['passed'],
  numeric_differences=len(report['numeric_differences']),numeric_budget_violations=len(report['numeric_budget_violations']),
  mission_differences=len(report['mission_differences']),execution_differences=len(report['execution_differences']))
 records.append(row);print('COMPARISON',json.dumps(row),flush=True)
summary=dict(source_revision='a2fa211b703e1548ac7cb658c4db88da325ce5f8',status='PASS' if all(r['passed'] for r in records) else 'DIFFERENCES_REQUIRE_INVESTIGATION',
 allocated_envs=worker['allocated_envs'],active_envs=worker['active_envs'],padding_envs=3800,horizon=1000,
 gpu='RTX3060 12GB',comparisons=records,initialization_s=worker['initialization_s'],rollout_s=worker['rollout_s'],
 cuda_free_total_bytes=worker['cuda_free_total_bytes'],wall_s=time.monotonic()-started,
 scope='Actual production 4000 allocated worlds, 2 real MATD3 checkpoints, 200 active +3800 inactive padding. Compared to same-checkpoint independent Val100 at canonical actor40x100. Not a new all4000-active stress run, multiGPU proof or convergence trial.')
(OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
if not all(r['passed'] for r in records):raise RuntimeError('Production-pool comparison failed; raw evidence retained')
