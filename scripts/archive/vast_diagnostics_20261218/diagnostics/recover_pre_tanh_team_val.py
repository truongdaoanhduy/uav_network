"""Recover only Val100 for a fully saved V421 team checkpoint; do not retrain."""
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path('/root/uav-v421-pre-tanh-study')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from baselines_clean.pre_tanh_reduction_v421 import PreTanhReductionConfigV421,PreTanhReductionMATD3V421
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.runtime_guards_v421 import make_env_v421
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.v419_actor_bank import _atomic_json
from scripts.eval_pool4000.case_bank_v421 import obtain_case_snapshot
from scripts.eval_pool4000.bank_transfer_v421 import restore_bank_snapshot
from scripts.eval_pool4000.coordinator import evaluation_source_digest
from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pre_tanh_study1000')
checkpoint=OUT/'team_mean/none/learner.pt'
saved_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
configure_strict_fp32();torch.cuda.set_device(0)
snapshot=obtain_case_snapshot(directory=OUT/'val_bank',seed=1000000044,size=100,
    protocol=PROTOCOL,device='cuda:0',horizon=1000,
    evaluator_digest=evaluation_source_digest(),contact_rule='v421_closed')
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
cfg=PreTanhReductionConfigV421(**payload['config'])
assert cfg.pre_tanh_reduction=='team_mean'
agent=PreTanhReductionMATD3V421(cfg,device='cuda:0');agent.load(checkpoint);agent.eval()
env=make_env_v421(use_warp=True,num_envs=100,obs_dim=91,cont_dim=5,disc_dim=8,
    horizon=1000,device='cuda:0',seed=1000000044,reward_mode='auto',
    strict_host_checks=False,contact_rule='v421_closed')
original_launch=env.world._launch
started=time.monotonic()
try:
    identity=restore_bank_snapshot(env,snapshot);del snapshot
    v=evaluate_vectorized(agent,env,horizon=1000,seed=1000000044,eval_tail_silent_steps=0)
    assert v['eval_overflow']==0
    v.update(seed_protocol=PROTOCOL,case_seeds=identity['case_seeds'],
        case_map_sha256=identity['case_map_sha256'])
finally:
    env.world._launch=original_launch
    env._closed_contact_rule_v421.close()
row=json.loads((OUT/'team_mean/none/identity.json').read_text())
window=json.loads((OUT/'team_mean/none/windows.jsonl').read_text().splitlines()[-1])
assert window['step']==1000 and window['updates']==3972
row.update(status='COMPLETE',norm='none',outer_steps=1000,env_steps=32000,updates=3972,
    validation=v,last_window=window['diagnostics'],elapsed_s=window['elapsed_s']+time.monotonic()-started,
    pre_tanh_reduction='team_mean',study_schema='V421_PRE_TANH_STUDY_1',
    replay_boundary_capacity=65536,baseline_formula_unchanged=False,heldout_used=False,
    test1000_performed=False,validation_recovered_separately=True,
    recovery_checkpoint_sha256=saved_sha,recovery_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==saved_sha
baseline=json.loads((OUT/'agent_mean/RESULT.json').read_text())
for key in ('initial_observation_sha256','initial_actor_linear_sha256','contact_contract','reward_contract'):
    assert row[key]==baseline[key],key
for key in ('case_seeds','case_map_sha256'):
    assert row['validation'][key]==baseline['validation'][key],key
_atomic_json(OUT/'team_mean/RECOVERED_RESULT.json',row)
_atomic_json(OUT/'PAIRED_RECOVERY_RESULTS.json',dict(results=[baseline,row],
    original_orchestration_status='FAILED',validation_recovered=True,training_repeated=False))
_atomic_json(OUT/'RECOVERY_STATUS.json',dict(status='COMPLETE',paired=True,
    original_status_preserved=True,validation_only=True,heldout_used=False,convergence_claim=False))
print(json.dumps(dict(status='COMPLETE',paired=True,updates=row['updates'],
    team_validation_return=v['eval_return_mean'],team_coverage=v['eval_coverage_mean'])),flush=True)
