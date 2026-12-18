"""One held-out Test1000 after all validation comparisons and GPU teardown."""
from pathlib import Path
import os,sys,json,time
ROOT=Path('/root/uav-v421-canonical-a2fa211')
E=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
VALID=E/'final-production-pool-20261218-r2'
OUT=E/'final-test1000-20261218';OUT.mkdir(exist_ok=False)
print('WAITING_FOR_SERIAL_VALIDATION',flush=True)
deadline=time.monotonic()+7200
def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
while alive(9198):
 if time.monotonic()>deadline:raise TimeoutError('Validation did not finish')
 time.sleep(5)
summary=json.loads((VALID/'SUMMARY.json').read_text())
if summary['status']!='PASS':raise RuntimeError('Pool validation did not pass; Test not started')
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
from baselines_clean.v419_actor_bank import read_bank,sha256_file
from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
from scripts.v419_deferred_val100_test1000 import rank_validation,_source_check,_eval_snapshot,_verify_aggregates,TEST_SEED
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL,validate_independent_record
bank_dir=VALID/'short_train/actor_bank';bank=read_bank(bank_dir);_source_check(bank)
worker=json.loads((VALID/'worker.json').read_text())
selected=max(zip(worker['results'],bank['snapshots']),key=lambda pair:rank_validation(pair[0]))
val,snap=selected
selection=dict(selected_vector_step=snap['vector_step'],selected_actor_sha256=snap['sha256'],
 selection='existing rank_validation on Val100 only',eligible=[s['vector_step'] for s in bank['snapshots']],
 validation_source=str(VALID/'worker.json'),test_seed=TEST_SEED,test_episodes=1000,
 source_revision='a2fa211b703e1548ac7cb658c4db88da325ce5f8',training_fixture='8 vector steps, E2; pipeline check, not convergence')
(OUT/'SELECTION_BEFORE_TEST.json').write_text(json.dumps(selection,indent=2))
print('START_TEST1000',json.dumps(selection),flush=True)
before=sha256_file(bank_dir/snap['file']);started=time.monotonic()
result=_eval_snapshot(bank=bank,snapshot=snap,bank_dir=bank_dir,device='cuda:0',
 eval_episodes=1000,batch_envs=1000,base_seed=TEST_SEED,seed_protocol=PROTOCOL)
_verify_aggregates(result,expected_count=1000);validate_independent_record(result,TEST_SEED,1000)
assert before==sha256_file(bank_dir/snap['file'])==snap['sha256']
assert result['eval_batch_envs']==1000 and result['requested_episodes']==1000
assert result['case_seeds']==list(range(TEST_SEED,TEST_SEED+1000))
assert len(set(result['case_map_sha256']))==1000
(OUT/'heldout_test.json').write_text(json.dumps(result,indent=2,allow_nan=False))
metrics={k:v for k,v in result['metrics'].items() if k!='episode_records'}
finish=dict(status='PASS',scope='Protocol/integration only:1000 concurrent worlds, 1000 completed independent-seed episodes; selected once using Val, never Test; not policy convergence or a full training run.',
 source_revision=selection['source_revision'],selection=selection,model_source_digest=_baseline_source_digest(),
 requested_episodes=1000,completed_episodes=len(result['metrics']['episode_records']),
 batch_envs=1000,unique_map_hashes=1000,wall_s=time.monotonic()-started,
 evaluation_numeric_protocol=result['evaluation_numeric_protocol'],metrics=metrics)
(OUT/'SUMMARY.json').write_text(json.dumps(finish,indent=2,allow_nan=False))
print(json.dumps(finish),flush=True)
