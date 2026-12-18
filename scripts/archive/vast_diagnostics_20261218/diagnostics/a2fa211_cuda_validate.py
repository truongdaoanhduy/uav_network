"""Measured post-fix validation, with unchanged frozen Actor banks and budget."""
from pathlib import Path
import sys,os,json,time,subprocess
ROOT=Path('/root/uav-v421-canonical-a2fa211')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/a2fa211-cuda-validation')
OUT.mkdir(exist_ok=False)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
import torch
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,_baseline_source_digest
from baselines_clean.v419_actor_bank import read_bank
from scripts.eval_pool4000.numeric_comparison_v421 import compare_evaluations
from scripts.v419_deferred_val100_test1000 import _eval_snapshot
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
configure_strict_fp32();torch.cuda.set_device(0)
records=[]
# Reclassify existing raw data without changing any tolerance or value.
for algo in ('matd3','masac'):
    prior=OUT.parent/'ee59-cuda-val100'
    a=json.loads((prior/f'{algo}_batch100.json').read_text())
    b=json.loads((prior/f'{algo}_batch50.json').read_text())
    report=compare_evaluations(a,b)
    (OUT/f'{algo}_old_raw_reclassified_v2.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    assert not report['passed'] and not report['mission_differences'] and report['numeric_budget_violations']
# Small real-CUDA check must pass before expensive Val100.
for phase,horizon,episodes,batches in [('quick',3,2,(2,1)),('val100',1000,100,(100,50))]:
    for algo in ('matd3','masac'):
        folder=OUT/f'{phase}_{algo}';folder.mkdir()
        bank_dir=OUT.parent/'ee59-cuda-validation'/f'{algo}_h{horizon}'/'actor_bank'
        bank=read_bank(bank_dir);snap=bank['snapshots'][1]
        assert bank['source_digest']==_baseline_source_digest(),'Model source mismatch; no checkpoint migration is permitted'
        kwargs=dict(bank=bank,snapshot=snap,bank_dir=bank_dir,device='cuda:0',eval_episodes=episodes,base_seed=1000000044,seed_protocol=PROTOCOL)
        started=time.monotonic()
        print('START',phase,algo,flush=True)
        left=_eval_snapshot(**kwargs,batch_envs=batches[0])
        (folder/'left.json').write_text(json.dumps(left,indent=2,allow_nan=False))
        print('LEFT_DONE',phase,algo,flush=True)
        right=_eval_snapshot(**kwargs,batch_envs=batches[1])
        (folder/'right.json').write_text(json.dumps(right,indent=2,allow_nan=False))
        report=compare_evaluations(left,right)
        (folder/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        row=dict(phase=phase,algo=algo,horizon=horizon,episodes=episodes,batches=list(batches),passed=report['passed'],numeric_differences=len(report['numeric_differences']),numeric_budget_violations=len(report['numeric_budget_violations']),mission_differences=len(report['mission_differences']),max_energy_difference=max((x['absolute_error'] for x in report['numeric_differences']),default=0),wall_s=time.monotonic()-started,inference_protocol=left['evaluation_numeric_protocol'])
        records.append(row);(OUT/'PROGRESS.json').write_text(json.dumps(records,indent=2));print(json.dumps(row),flush=True)
        if phase=='quick' and not report['passed']:raise RuntimeError('Quick numerical gate failed; Val100 not started')
summary=dict(source_revision='a2fa211b703e1548ac7cb658c4db88da325ce5f8',status='PASS' if all(r['passed'] for r in records) else 'DIFFERENCES_REQUIRE_INVESTIGATION',comparisons=records,model_source_digest=_baseline_source_digest(),scope='Same unmodified ee59 Actor tensor banks, model source digest unchanged. Canonical CUDA reference layout plus passive FP64 energy totals. E100 vs50 Val100; not a full4000-versus100 whole-world-state proof.')
(OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
