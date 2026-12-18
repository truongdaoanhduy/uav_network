"""Measured CUDA batch comparison; retain failures without relaxing any tolerance."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path('/root/uav-ee59-fp32-validation')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/ee59-cuda-validation')
OUT.mkdir(exist_ok=False)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path[:3])}
py=sys.executable
records=[]
def command(name,args):
 started=time.monotonic()
 with (OUT/(name+'.log')).open('w') as stream:
  code=subprocess.call([py,*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
 row={'stage':name,'exit_code':code,'wall_s':time.monotonic()-started}
 records.append(row);(OUT/'PROGRESS.json').write_text(json.dumps(records,indent=2)+'\n')
 print(json.dumps(row),flush=True)
 return code
rc=command('cuda_regression',['-m','pytest','-q','tests/test_v421_numeric_comparison.py',
 'tests/test_v421_narrow_inject.py','tests/test_v421_runtime_fault_guards.py',
 'tests/test_v422_no_route_backoff.py','tests/test_v422_no_route_world.py',
 '-k','cuda or numeric_comparison','--junitxml='+str(OUT/'cuda_regression.xml')])
if rc:raise RuntimeError('CUDA regression failed; preserved log')
import torch
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.v419_actor_bank import read_bank
from baselines_clean.eval_numeric_comparison_v421 import compare_evaluations
from scripts.v419_deferred_val100_test1000 import _eval_snapshot
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
configure_strict_fp32();torch.cuda.set_device(0)
comparisons=[]
for horizon in (3,1000):
 for algo in ('matd3','masac'):
  name=f'{algo}_h{horizon}'
  folder=OUT/name
  rc=command(name+'_train5',['baselines_clean/unified_e2e_train_eval_2xt4.py',
   '--mode','single_gpu','--device','cuda:0','--algo',algo,'--seed','44',
   '--tau','0.01','--num-envs','2','--replay-capacity','16','--boundary-capacity','0',
   '--batch-size','4','--utd','4','--outer-steps','5','--warmup-outer-steps','2',
   '--horizon',str(horizon),'--obs-dim','91','--cont-dim','5','--disc-dim','8',
   '--contact-rule','v421_closed','--eval-envs','0','--eval-interval','0',
   '--log-interval','2','--checkpoint-dir',str(folder),'--actor-snapshot-every','3',
   '--training-fig10-metrics'])
  if rc:raise RuntimeError(name+' training failed')
  bank=read_bank(folder/'actor_bank');snapshot=bank['snapshots'][1]
  kwargs=dict(bank=bank,snapshot=snapshot,bank_dir=folder/'actor_bank',
   device='cuda:0',eval_episodes=2,base_seed=1000000044,seed_protocol=PROTOCOL)
  started=time.monotonic()
  left=_eval_snapshot(**kwargs,batch_envs=2)
  (folder/'batch2.json').write_text(json.dumps(left,indent=2,allow_nan=False)+'\n')
  right=_eval_snapshot(**kwargs,batch_envs=1)
  (folder/'batch1.json').write_text(json.dumps(right,indent=2,allow_nan=False)+'\n')
  report=compare_evaluations(left,right)
  (folder/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
  row=dict(algo=algo,horizon=horizon,episodes=2,batches=[2,1],passed=report['passed'],
   numeric_differences=len(report['numeric_differences']),
   mission_differences=len(report['mission_differences']),
   max_energy_difference=max((r['absolute_error'] for r in report['numeric_differences']),default=0.),
   wall_s=time.monotonic()-started)
  comparisons.append(row);(OUT/'COMPARISONS.json').write_text(json.dumps(comparisons,indent=2)+'\n')
  print(json.dumps(row),flush=True)
result=dict(source_revision='ee59dc6',status='PASS' if all(x['passed'] for x in comparisons) else 'DIFFERENCES_REQUIRE_INVESTIGATION',
 comparisons=comparisons,scope='E2 versus E1 CUDA, horizons3/1000; main4000 config unchanged; not a4000-versus100 proof')
(OUT/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
