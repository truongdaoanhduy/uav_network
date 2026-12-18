"""Fixed physical worlds, checkpoint, seeds and FP64 observer; only Actor layout varies."""
from pathlib import Path
import os,sys,json,time,hashlib
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
ROOT=Path('/root/uav-v421-canonical-a2fa211')
E=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
OUT=E/'test1000-all55-causal-20261218'
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
mode=sys.argv[1];assert mode in ('native1000','pool40x100')
import torch
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_agents_v414 import build_agent
from baselines_clean.training_runtime_v421 import make_training_env_v421
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.v419_actor_bank import read_bank
from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
from scripts.eval_pool4000.canonical_inference_v421 import CanonicalEvalInferenceV421
from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
changes=json.loads((E/'legacy-vs-v2-full-schema-20261218/non_energy_differences.json').read_text())
cases=sorted({r['case_id'] for r in changes});assert len(cases)==55
seeds=[2000000044+c for c in cases]
old=json.loads((E/'release4000/deferred/heldout_test.json').read_text())
new=json.loads((E/'final-test1000-20261218/heldout_test.json').read_text())
maps=[old['case_map_sha256'][c] for c in cases]
assert maps==[new['case_map_sha256'][c] for c in cases]
assert seeds==[old['case_seeds'][c] for c in cases]==[new['case_seeds'][c] for c in cases]
bank_dir=E/'final-production-pool-20261218-r2/short_train/actor_bank'
bank=read_bank(bank_dir);snap=bank['snapshots'][0]
checkpoint=bank_dir/snap['file'];assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==snap['sha256']
state=torch.load(checkpoint,map_location='cpu',weights_only=True)
configure_strict_fp32();torch.cuda.set_device(0);started=time.monotonic()
def make(n):
 return make_training_env_v421(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,disc_dim=8,
  horizon=1000,device=torch.device('cuda:0'),seed=seeds[0],reward_mode='auto',
  strict_host_checks=False,contact_rule=bank.get('contact_rule','v420'))
env=make(len(cases));reference=make(1)
identity=prepare_independent_seed_bank(env,reference,seeds)
assert identity['case_map_sha256']==maps
del reference
agent=build_agent(algo='matd3',share_param=bank['share_param'],num_agents=6,obs_dim=91,
 cont_dim=5,disc_dim=8,device=torch.device('cuda:0'),seed=44,num_envs=1000 if mode=='native1000' else len(cases),
 xy_geometry=bank['xy_geometry'],tau=bank['tau'],pre_tanh_reg=float(bank.get('pre_tanh_reg',0)))
agent.actor.load_state_dict(state['actor_state'],strict=True);agent.eval()
indices=torch.tensor(cases,device='cuda:0',dtype=torch.long)
if mode=='pool40x100':
 implementation=CanonicalEvalInferenceV421(agent,num_envs=len(cases))
 implementation.indices.copy_(indices)
else:
 staging=torch.zeros((1000,6,91),device='cuda:0',dtype=torch.float32)
 class Native:
  def act(self,obs,explore=False):
   staging.zero_();staging.index_copy_(0,indices,obs)
   a,d=agent.act(staging,explore=False)
   return a.index_select(0,indices),None if d is None else d.index_select(0,indices)
 implementation=Native()
initial=[];first_actions=[]
class Trace:
 def act(self,obs,explore=False):
  a,d=implementation.act(obs,explore=False)
  if not initial:
   initial.extend(hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest() for x in obs)
   first_actions.extend(a.detach().cpu().tolist())
  return a,d
probe=PreciseEnergyEvalProbeV421(env)
try:
 oracle=evaluate_vectorized(Trace(),env,horizon=1000,seed=seeds[0],eval_tail_silent_steps=0)
 assert oracle['eval_overflow']==0
 records=probe.result()['episode_records']
 assert len(records)==len(cases)
 for c,seed,m,row in zip(cases,seeds,maps,records):
  row.update(case_id=c,eval_seed=seed,map_sha256=m)
 result=dict(mode=mode,physical_worlds=len(cases),horizon=1000,case_ids=cases,
  case_seeds=seeds,case_map_sha256=maps,initial_observation_sha256=initial,initial_actions=first_actions,
  actor_sha256=snap['sha256'],actor_tensor_digest='5423b3ab53402597704040a32be65df94b52d35d569cf060e8be42fdfda1a80b',
  evaluator_source_revision='a2fa211b703e1548ac7cb658c4db88da325ce5f8',
  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  wall_s=time.monotonic()-started,oracle=oracle,episode_records=records)
 (OUT/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps(dict(mode=mode,status='COMPLETE',physical_worlds=len(cases),wall_s=result['wall_s'])),flush=True)
finally:probe.close()
