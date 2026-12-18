from pathlib import Path
import sys,json
R=Path('/root/uav-ee59-fp32-validation');sys.path[:0]=[str(R),str(R/'research/zhang_xue/src'),str(R/'baselines/matd3_masac/src')]
import torch
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_agents_v414 import build_agent
from baselines_clean.v419_actor_bank import read_bank
configure_strict_fp32();torch.cuda.set_device(0)
p=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/ee59-cuda-validation/matd3_h1000/actor_bank');b=read_bank(p);s=b['snapshots'][1];state=torch.load(p/s['file'],map_location='cpu',weights_only=True)
a=build_agent(algo='matd3',share_param=b['share_param'],num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device('cuda:0'),seed=44,num_envs=100,xy_geometry=b['xy_geometry'],tau=b['tau'],pre_tanh_reg=float(b.get('pre_tanh_reg',0)))
a.actor.load_state_dict(state['actor_state'],strict=True);a.eval()
torch.manual_seed(44);x=torch.rand((100,6,91),device='cuda',dtype=torch.float32)
with torch.inference_mode():
 one=a.actor(x,return_preactivation=True);lo=a.actor(x[:50],return_preactivation=True);hi=a.actor(x[50:],return_preactivation=True)
 rows=[]
 for name,v,l,h in zip(['continuous','discrete_logits','pre_tanh'],one,lo,hi):
  z=torch.cat([l,h]);rows.append(dict(field=name,max_abs=float((v-z).abs().max().cpu()),different_elements=int((v!=z).sum().cpu())))
result=dict(scope='Frozen actual step3 MATD3 actor; synthetic identical bounded observations; batch100 vs50. Not a physical rollout.',rows=rows)
Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/actor_batch_tensor_probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
