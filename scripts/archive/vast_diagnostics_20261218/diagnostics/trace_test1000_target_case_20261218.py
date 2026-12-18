"""One unchanged world/case/policy; only native1000 vs pool40x100 Actor execution varies."""
from pathlib import Path
import os,sys,json,time,gc,hashlib
ROOT=Path('/root/uav-v421-canonical-a2fa211')
E=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
case=int(sys.argv[1])
OUT=E/'test1000-seven-target-cases-20261218'/f'case_{case:04d}';OUT.mkdir(parents=True,exist_ok=False)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
import torch,warp as wp,numpy as np
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_agents_v414 import build_agent
from baselines_clean.training_runtime_v421 import make_training_env_v421
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.v419_actor_bank import read_bank
from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
from scripts.eval_pool4000.canonical_inference_v421 import CanonicalEvalInferenceV421
from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
configure_strict_fp32();torch.cuda.set_device(0)
seed=2000000044+case
old=json.loads((E/'release4000/deferred/heldout_test.json').read_text())
new=json.loads((E/'final-test1000-20261218/heldout_test.json').read_text())
assert old['case_seeds'][case]==new['case_seeds'][case]==seed
expected_map=old['case_map_sha256'][case];assert new['case_map_sha256'][case]==expected_map
bank_dir=E/'final-production-pool-20261218-r2/short_train/actor_bank'
bank=read_bank(bank_dir);snap=bank['snapshots'][0];state=torch.load(bank_dir/snap['file'],map_location='cpu',weights_only=True)
rows=[]
for mode in ('native1000','pool40x100'):
 print('START',mode,'seed',seed,flush=True);started=time.monotonic()
 kwargs=dict(use_warp=True,num_envs=1,obs_dim=91,cont_dim=5,disc_dim=8,horizon=1000,device=torch.device('cuda:0'),seed=seed,reward_mode='auto',strict_host_checks=False,contact_rule=bank.get('contact_rule','v420'))
 env=make_training_env_v421(**kwargs);reference=make_training_env_v421(**kwargs)
 identity=prepare_independent_seed_bank(env,reference,[seed])
 assert identity['case_map_sha256']==[expected_map]
 del reference
 agent=build_agent(algo='matd3',share_param=bank['share_param'],num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device('cuda:0'),seed=44,num_envs=1000 if mode=='native1000' else 1,xy_geometry=bank['xy_geometry'],tau=bank['tau'],pre_tanh_reg=float(bank.get('pre_tanh_reg',0)))
 agent.actor.load_state_dict(state['actor_state'],strict=True);agent.eval()
 if mode=='pool40x100':implementation=CanonicalEvalInferenceV421(agent,num_envs=1,episode_offset=case)
 else:
  staging=torch.zeros((1000,6,91),device='cuda:0',dtype=torch.float32)
  class Native:
   def act(self,obs,explore=False):
    staging.zero_();staging[case].copy_(obs[0])
    a,d=agent.act(staging,explore=False)
    return a[case:case+1],None if d is None else d[case:case+1]
  implementation=Native()
 actions=[];discs=[];positions=[];tp=[];energy=[];initial=[]
 class TraceAgent:
  def act(self,obs,explore=False):
   if not initial:initial.append(hashlib.sha256(obs.detach().cpu().numpy().tobytes()).hexdigest())
   a,d=implementation.act(obs,explore=False);actions.append(a.detach().clone());discs.append(d.detach().clone())
   return a,d
 original_step=env.step
 def step(*args,**kwargs):
  out=original_step(*args,**kwargs)
  with env._warp_scope():
   b=env.world.buffers
   positions.append(wp.to_torch(b['positions'])[0].clone())
   confirmed=wp.to_torch(b['gcs_tp_active'] if env.world.params.enable_tp_unlatch else b['gcs_tp'])
   truth=wp.to_torch(b['truth'])
   tp.append(((confirmed[0]!=0)&(truth[0]!=0)).sum().clone())
  info=out[-1];energy.append(info['energy_j'][0].clone())
  return out
 env.step=step;probe=PreciseEnergyEvalProbeV421(env)
 try:
  result=evaluate_vectorized(TraceAgent(),env,horizon=1000,seed=seed,eval_tail_silent_steps=0)
  assert result['eval_overflow']==0
  record=probe.result()['episode_records'][0]
  arrays=dict(actions=torch.cat(actions).cpu().numpy(),discs=torch.cat(discs).cpu().numpy(),
   positions=torch.stack(positions).cpu().numpy(),true_targets=torch.stack(tp).cpu().numpy(),
   energy=torch.stack(energy).cpu().numpy())
  np.savez_compressed(OUT/(mode+'.npz'),**arrays)
  row=dict(mode=mode,seed=seed,case_row=case,map_sha256=expected_map,initial_observation_sha256=initial[0],
   actor_sha256=snap['sha256'],episode=record,wall_s=time.monotonic()-started)
  rows.append(row);(OUT/(mode+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
  print('DONE',json.dumps({k:v for k,v in row.items() if k!='episode'}), 'targets',record['gcs_true_targets'],flush=True)
 finally:probe.close()
 del probe,env,agent,implementation;gc.collect();torch.cuda.empty_cache()
a=np.load(OUT/'native1000.npz');b=np.load(OUT/'pool40x100.npz')
def first(mask):
 ids=np.flatnonzero(mask);return None if len(ids)==0 else int(ids[0])+1
report=dict(scope='One real E1 world in both variants; identical Actor tensors/map/seed/initial obs; Actor-only native1000 versus existing pool40x100. FP64 observer same both sides. Not all1000-case causal proof.',
 seed=seed,case_row=case,rows=rows,initial_observations_equal=rows[0]['initial_observation_sha256']==rows[1]['initial_observation_sha256'],
 first_action_difference_tick=first(np.any(a['actions']!=b['actions'],axis=(1,2))),
 first_discrete_action_difference_tick=first(np.any(a['discs']!=b['discs'],axis=1)),
 first_position_difference_tick=first(np.any(a['positions']!=b['positions'],axis=(1,2))),
 first_true_target_count_difference_tick=first(a['true_targets']!=b['true_targets']),
 max_action_difference=float(np.max(np.abs(a['actions']-b['actions']))),
 max_position_difference_m=float(np.max(np.abs(a['positions']-b['positions']))),
 old_test_targets=old['metrics']['episode_records'][case]['gcs_true_targets'],
 new_test_targets=new['metrics']['episode_records'][case]['gcs_true_targets'],
 controlled_native_targets=rows[0]['episode']['gcs_true_targets'],
 controlled_canonical_targets=rows[1]['episode']['gcs_true_targets'])
report['reproduces_both_test_target_counts']=(report['old_test_targets']==report['controlled_native_targets'] and report['new_test_targets']==report['controlled_canonical_targets'])
(OUT/'SUMMARY.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
