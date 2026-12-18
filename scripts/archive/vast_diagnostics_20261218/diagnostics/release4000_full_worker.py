"""Exercise 4000 active lanes for a full horizon using freshly created V421 actors."""
from pathlib import Path
import sys,json,time,copy
ROOT=Path('/root/uav-v421-release4000')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from baselines_clean.v419_actor_bank import read_bank,_atomic_json
from baselines_clean.journal_v420 import append_records
from scripts.eval_pool4000.worker import run_worker
from scripts.eval_pool4000.coordinator import evaluation_source_digest,verify_worker
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
import baselines_clean.unified_e2e_evaluation_v414 as evaluation
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/release4000')
folder=OUT/'full_active';folder.mkdir(exist_ok=False)
bank_dir=OUT/'short_train/actor_bank'
bank=read_bank(bank_dir)
assert len(bank['snapshots'])==2 and bank['contact_rule']=='v421_closed'
jobs=[dict(snapshot=s,bank_dir=str(bank_dir),origin='actor150_plot') for s in bank['snapshots']]
request=dict(bank=bank,jobs=copy.deepcopy(jobs*20),seed=1000000044,
    evaluation_source_digest=evaluation_source_digest(),device='cuda:0',
    allocated_envs=4000,cohort_size=100,seed_bank_dir=str(folder/'case_banks'),
    seed_protocol=PROTOCOL)
_atomic_json(folder/'request.json',request)
original_evaluate=evaluation.evaluate_vectorized
def watched_evaluate(agent,pool,**kwargs):
    original_step=pool.step
    ticks=[0]
    def watched_step(*args,**options):
        output=original_step(*args,**options);ticks[0]+=1
        if ticks[0]%50==0:print(json.dumps(dict(enqueued_ticks=ticks[0],horizon=1000,active_envs=4000)),flush=True)
        return output
    pool.step=watched_step
    try:return original_evaluate(agent,pool,**kwargs)
    finally:pool.step=original_step
evaluation.evaluate_vectorized=watched_evaluate
start=time.monotonic();result=run_worker(request)
_atomic_json(folder/'result.json',result)
verify_worker(result,request)
assert result['allocated_envs']==result['active_envs']==4000
assert len(result['results'])==40
aggregate=lambda m:{k:v for k,v in m.items() if k!='episode_records'}
for slot,row in enumerate(result['results']):
    assert row['metrics']['completed_episodes']==100
    assert row['metrics']['invalid_cohort_episodes']==0
    assert aggregate(row['metrics'])==aggregate(result['results'][slot%2]['metrics']),slot
summary=dict(status='PASS',source_revision='f297f10',allocated_envs=4000,active_envs=4000,
    contact_rule='v421_closed',horizon=1000,logical_cohorts=40,unique_real_checkpoints=2,
    repeated_checkpoints_for_stress=True,converged_policy_claim=False,
    checkpoint_performance_comparison=False,episodes=4000,unique_validation_cases_per_checkpoint=100,
    same_checkpoint_cohort_metrics_exact=True,wall_s=time.monotonic()-start,
    rollout_s=result['rollout_s'],initialization_s=result['initialization_s'],
    cuda_free_total_bytes=result['cuda_free_total_bytes'],
    active_env_steps_per_s=result['active_env_steps_per_s'],
    evaluation_source_digest=request['evaluation_source_digest'])
_atomic_json(folder/'SUMMARY.json',summary)
# Publish each of the two real checkpoints once, without averaging repeated cohorts.
deferred=OUT/'deferred';deferred.mkdir(exist_ok=False)
append_records(deferred/'validation_snapshots.jsonl',result['results'][:2])
print(json.dumps(summary),flush=True)
