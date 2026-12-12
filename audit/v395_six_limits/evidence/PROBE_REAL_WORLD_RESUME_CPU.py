import torch,copy
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
from scripts.gpu.one_hop_checkpoint_v383 import world_arrays

def make(seed=44,horizon=10):
 return WarpOneHopZeroSyncAdapter(num_envs=1,seed=seed,device=torch.device('cpu'),horizon=horizon,compact_obs=True,strict_host_checks=False)
def act(env):
 return torch.zeros((1,6,4),dtype=torch.float32),torch.full((1,6),7,dtype=torch.uint8)

a=make();a.reset(seed=44)
for _ in range(2):a.step(*act(a))
state=a.state_dict();print('WARP_EXPORT_ARRAYS',len(state['world_state']['data']['arrays']))
b=make();b.reset(seed=44);b.load_state_dict(state)
keys=['episode_step','pos_xy','battery','gcs_tp','v288_prev_ignorance']
for name in keys:
 aa=torch.as_tensor(a.world.buffers[name].numpy());bb=torch.as_tensor(b.world.buffers[name].numpy())
 assert torch.equal(aa,bb),name
print('REAL_WORLD_RESTORE_STATE_INITIAL_EQUAL',len(keys))
for t in range(3):
 ra=a.step(*act(a));rb=b.step(*act(b))
 for k,(va,vb) in enumerate(zip(ra[:5],rb[:5])):
  assert torch.equal(va,vb),(t,k,(va-vb).abs().max())
 assert torch.equal(ra[5]['gcs_offered'],rb[5]['gcs_offered'])
 print('REAL_WORLD_RESUME_STEP_MATCH',t)
# Attempt incompatible world horizon; should be rejected but V395 ignores it.
c=make(horizon=17);c.reset(seed=44)
try:
 c.load_state_dict(state)
 print('RED_ACCEPTED_INCOMPATIBLE_HORIZON',a.world.params.horizon,c.world.params.horizon)
except Exception as exc:
 print('REJECTED_INCOMPATIBLE_HORIZON',type(exc).__name__,str(exc)[:180])
# Attempt different seed; should also be rejected if claiming exact compatibility.
d=make(seed=45);d.reset(seed=45)
try:
 d.load_state_dict(state)
 print('RED_ACCEPTED_INCOMPATIBLE_SEED',a.world.params.seed,d.world.params.seed)
except Exception as exc:
 print('REJECTED_INCOMPATIBLE_SEED',type(exc).__name__,str(exc)[:180])
