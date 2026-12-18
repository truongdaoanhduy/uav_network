"""Val100 common-case CUDA comparison at two batching sizes, unchanged policy."""
from pathlib import Path
import json, os, sys, time
ROOT=Path('/root/uav-ee59-fp32-validation')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/ee59-cuda-val100')
OUT.mkdir(exist_ok=False)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
import torch
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.v419_actor_bank import read_bank
from baselines_clean.eval_numeric_comparison_v421 import compare_evaluations
from scripts.v419_deferred_val100_test1000 import _eval_snapshot
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
configure_strict_fp32();torch.cuda.set_device(0)
rows=[]
for algo in ('matd3','masac'):
    bank_dir=OUT.parent/'ee59-cuda-validation'/f'{algo}_h1000'/'actor_bank'
    bank=read_bank(bank_dir); snapshot=bank['snapshots'][1]
    kwargs=dict(bank=bank,snapshot=snapshot,bank_dir=bank_dir,device='cuda:0',eval_episodes=100,base_seed=1000000044,seed_protocol=PROTOCOL)
    t=time.monotonic()
    print('START',algo,flush=True)
    left=_eval_snapshot(**kwargs,batch_envs=100)
    (OUT/f'{algo}_batch100.json').write_text(json.dumps(left,indent=2,allow_nan=False))
    print('LEFT_DONE',algo,flush=True)
    right=_eval_snapshot(**kwargs,batch_envs=50)
    (OUT/f'{algo}_batch50.json').write_text(json.dumps(right,indent=2,allow_nan=False))
    report=compare_evaluations(left,right)
    (OUT/f'{algo}_comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    row=dict(algo=algo,episodes=100,horizon=1000,batches=[100,50],passed=report['passed'],numeric_differences=len(report['numeric_differences']),mission_differences=len(report['mission_differences']),max_energy_difference=max((x['absolute_error'] for x in report['numeric_differences']),default=0),wall_s=time.monotonic()-t)
    rows.append(row)
    (OUT/'PROGRESS.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
result=dict(source_revision='ee59dc6',status='PASS' if all(x['passed'] for x in rows) else 'DIFFERENCES_REQUIRE_INVESTIGATION',comparisons=rows,scope='Val100, CUDA batch100 vs50, horizon1000, same frozen step3 actor per algorithm. Not 4000 pool parity or training quality proof.')
(OUT/'SUMMARY.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
