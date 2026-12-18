"""Complete only deterministic Val100 for a saved, interrupted norm learner."""
import sys,time,json,hashlib
from pathlib import Path
ROOT=Path('/root/uav-v421-current')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3V421
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_evaluation_v414 import _make_env as make_env_v421
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.v419_actor_bank import _atomic_json
out=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/norm_cuda_1000')
folder=out/'layernorm'
if (folder/'complete.json').exists():
    print('LayerNorm validation was already completed; retaining original result',flush=True)
    raise SystemExit(0)
identity=json.loads((folder/'identity.json').read_text())
last=json.loads((folder/'windows.jsonl').read_text().splitlines()[-1])
assert last['step']==1000
configure_strict_fp32();torch.cuda.set_device(0)
model=HiddenNormMATD3V421(device='cuda:0',**identity['config'])
model.load(folder/'learner.pt',load_optimizers=False)
model.eval()
env=make_env_v421(use_warp=True,num_envs=100,obs_dim=91,cont_dim=5,disc_dim=8,horizon=1000,
    device=torch.device('cuda:0'),seed=1000000044,reward_mode='auto',strict_host_checks=False)
start=time.monotonic()
validation=evaluate_vectorized(model,env,horizon=1000,seed=1000000044,eval_tail_silent_steps=0)
result=dict(status='COMPLETE',norm='layernorm',**identity,outer_steps=1000,env_steps=32000,
    updates=last['updates'],elapsed_s=last['elapsed_s']+time.monotonic()-start,
    last_window=last['diagnostics'],validation=validation,test1000_performed=False,
    validation_resumed_from_saved_learner=True,validation_seed_protocol='legacy_v420',
    learner_sha256=hashlib.sha256((folder/'learner.pt').read_bytes()).hexdigest())
_atomic_json(folder/'complete.json',result)
saved=json.loads((out/'results.json').read_text())
saved['results']=[r for r in saved['results'] if r['norm']!='layernorm']+[result]
_atomic_json(out/'results.json',saved)
print(json.dumps(result),flush=True)
