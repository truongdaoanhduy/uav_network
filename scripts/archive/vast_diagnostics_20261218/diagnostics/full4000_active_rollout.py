"""Full horizon stress, 40 cohorts from two repeated real diagnostic checkpoints."""
from pathlib import Path
import sys,json,time,copy
root=Path('/root/uav-v421-4000-lossless')
sys.path[:0]=[str(root),str(root/'research/zhang_xue/src')]
from scripts.eval_pool4000.worker import run_worker
from scripts.eval_pool4000.coordinator import evaluation_source_digest
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
original=base/'pool4000_pipeline/deferred/pool4000/wave0000_gpu00_6d64d89ecc91f849.request.json'
request=json.loads(original.read_text())
assert len(request['jobs'])==2
request['jobs']=copy.deepcopy(request['jobs']*20)
request['evaluation_source_digest']=evaluation_source_digest()
request['seed_bank_dir']=str(base/'full4000_active/case_banks')
out=base/'full4000_active';out.mkdir(exist_ok=False)
(out/'request.json').write_text(json.dumps(request,indent=2)+'\n')
import baselines_clean.unified_e2e_evaluation_v414 as evaluation
original_evaluate=evaluation.evaluate_vectorized
def watched_evaluate(agent,pool,**kwargs):
 original_step=pool.step
 ticks=[0]
 def watched_step(*args,**options):
  result=original_step(*args,**options)
  ticks[0]+=1
  if ticks[0]%50==0:
   print(json.dumps(dict(enqueued_ticks=ticks[0],horizon=1000,active_envs=4000)),flush=True)
  return result
 pool.step=watched_step
 try:return original_evaluate(agent,pool,**kwargs)
 finally:pool.step=original_step
evaluation.evaluate_vectorized=watched_evaluate
start=time.monotonic()
result=run_worker(request)
(out/'result.json').write_text(json.dumps(result)+'\n')
assert result['allocated_envs']==result['active_envs']==4000
assert len(result['results'])==40
for i,row in enumerate(result['results']):
 assert row['metrics']['completed_episodes']==100
 assert row['metrics']['invalid_cohort_episodes']==0
 aggregate=lambda m:{k:v for k,v in m.items() if k!='episode_records'}
 assert aggregate(row['metrics'])==aggregate(result['results'][i%2]['metrics']),i
summary=dict(status='PASS',allocated_envs=4000,active_envs=4000,
    horizon=1000,logical_cohorts=40,unique_real_checkpoints=2,
    repeated_checkpoints_for_stress=True,converged_policy_claim=False,
    checkpoint_performance_comparison=False,episodes=4000,
    same_checkpoint_cohort_metrics_exact=True,wall_s=time.monotonic()-start,
    evaluation_source_digest=request['evaluation_source_digest'])
(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
