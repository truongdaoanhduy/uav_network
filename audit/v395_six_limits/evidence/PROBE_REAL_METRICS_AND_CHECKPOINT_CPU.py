import torch,json
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter,evaluate_vectorized
from scripts.gpu.one_hop_checkpoint_v383 import world_arrays

class Gcs:
 def act(self,obs,explore=False):
  e,n,_=obs.shape
  return torch.zeros((e,n,4),device=obs.device),torch.full((e,n),7,dtype=torch.uint8,device=obs.device)

env=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device=torch.device('cpu'),horizon=27,compact_obs=True,strict_host_checks=False)
print('BUFFER_KEYS',sorted(env.world.buffers))
print('NETWORK_KEYS',sorted(env.world.network.data))
print('WORLD_ARRAYS',len(world_arrays(env.world)))
print('WORLD_PARAMS',{'horizon':env.world.params.horizon,'seed':env.world.params.seed})
try:
 result=evaluate_vectorized(Gcs(),env,horizon=27,seed=44,eval_tail_silent_steps=12)
 print('REAL_EVALUATION',json.dumps(result,sort_keys=True,default=str))
except Exception as exc:
 print('REAL_EVALUATION_EXCEPTION',repr(exc));raise
