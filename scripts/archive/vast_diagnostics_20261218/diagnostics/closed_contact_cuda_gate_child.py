"""CUDA evidence for the separately approved V421 closed-contact scenario."""
from pathlib import Path
import json,sys
ROOT=Path('/root/uav-v421-contact');sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import numpy as np
import torch,warp as wp
from baselines_clean.closed_contact_kernel_v421 import extra_swept_closed_contact_v421
from baselines_clean.runtime_guards_v421 import make_env_v421
from scripts.maintenance.verify_scenario_lock_v421 import check
assert not check(ROOT)
device='cuda:0';torch.cuda.set_device(0);wp.init()
records=[]
for shape,fourth in [('rectangle',-1.),('circle',0.)]:
    starts=[[-2.,1.],[0.,1.],[1.,0.],[0.,0.],[-2.,0.],[-2.,2.]]
    ends=[[2.,1.],[2.,1.],[2.,0.],[2.,0.],[2.,0.],[2.,2.]]
    pos=np.zeros((6,6,3),np.float32);prev=np.zeros((6,6,2),np.float32)
    pos[:,0,:2]=ends;prev[:,0]=starts
    battery=np.zeros((6,6),np.float32);battery[:,0]=100.
    buildings=np.tile(np.array([[0.,0.,1.,fourth]],np.float32),(6,1))
    arrays=[wp.array(a,dtype=wp.float32,device=device) for a in [pos,prev,battery,buildings]]
    reward=wp.zeros(6,dtype=wp.float32,device=device);components=wp.zeros((6,8),dtype=wp.float32,device=device)
    reason=wp.zeros(6,dtype=wp.uint8,device=device);violations=wp.zeros((6,3),dtype=wp.int32,device=device)
    blocked=wp.zeros(6,dtype=wp.uint8,device=device)
    wp.launch(extra_swept_closed_contact_v421,6,[*arrays,1,1,50.,reward,components,reason,violations,blocked,10.],device=device)
    np.testing.assert_array_equal(violations.numpy()[:,0],[1,1,1,0,1,0])
    records.append(dict(shape=shape,violations=violations.numpy().tolist()))
def make(rule):
    return make_env_v421(use_warp=True,num_envs=2,obs_dim=91,cont_dim=5,disc_dim=8,
        horizon=4,device=torch.device(device),seed=44,reward_mode='auto',strict_host_checks=False,
        contact_rule=rule)
env=make('v421_closed');obs=env.reset(seed=44)
action=torch.zeros(2,6,5,device=device);dest=torch.zeros(2,6,dtype=torch.uint8,device=device)
for _ in range(2):env.step(action,dest,auto_reset=False)
assert env._closed_contact_rule_v421.replaced_launches==2
state=env.world.export_state_dict();target=make('v421_closed');target.world.load_state_dict(state)
legacy=make('v420')
try:legacy.world.load_state_dict(state)
except ValueError:pass
else:raise AssertionError('Cross-physics restore was accepted')
output=dict(status='PASS',device=device,contact_rule='v421_closed',kernel_cases=records,
    real_dispatches=2,matching_full_world_restore=True,cross_rule_restore_rejected=True)
Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/closed-contact-cuda.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output),flush=True)

# Exact device clocks beyond FP32's consecutive integer range.
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32
clock_rows=[]
for count in (2**24,2**25,2**53+1):
    p=torch.nn.Parameter(torch.ones((2,2),device='cuda:0'))
    opt=ZeroDriftMaskedAdamFP32([p],num_agents=2)
    opt.state[p]['step'].fill_(count);p.grad=torch.ones_like(p)
    opt.step(torch.tensor([True,False],device='cuda:0'))
    got=opt.state[p]['step'].cpu().tolist()
    assert got==[count+1,count],got
    assert torch.isfinite(p).all()
    clock_rows.append(dict(initial=count,actual=got))
Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/optimizer-int64-clock-cuda.json').write_text(json.dumps(dict(status='PASS',cases=clock_rows),indent=2)+'\n')
