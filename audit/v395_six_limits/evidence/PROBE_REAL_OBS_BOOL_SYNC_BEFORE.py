import os,sys,torch,inspect,collections
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
agent=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device=torch.device('cpu'),horizon=5,compact_obs=True,strict_host_checks=False)
print('strict_host_checks flag',agent.strict_host_checks)
print('observed signature',inspect.signature(agent._hop_obs_fn))
print('hop_accepts_strict',agent._hop_obs_accepts_strict)
counts=collections.Counter()
old_bool=torch.Tensor.__bool__
old_item=torch.Tensor.item

def count_bool(self):
 counts['tensor_bool']+=1
 return old_bool(self)
def count_item(self,*args,**kwargs):
 counts['tensor_item']+=1
 return old_item(self,*args,**kwargs)
torch.Tensor.__bool__=count_bool
torch.Tensor.item=count_item
try:
 obs=agent.reset(seed=44)
 print('RESET_OBS_SHAPE',tuple(obs.shape),'RESET_SYNC_COUNTS',dict(counts))
 counts.clear()
 cont=torch.zeros((1,6,4),dtype=torch.float32)
 disc=torch.zeros((1,6),dtype=torch.uint8)
 out=agent.step(cont,disc)
 print('STEP_REWARD_SHAPE',tuple(out[1].shape),'STEP_SYNC_COUNTS',dict(counts))
finally:
 torch.Tensor.__bool__=old_bool
 torch.Tensor.item=old_item
