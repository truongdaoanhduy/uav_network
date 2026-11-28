"""Real PyTorch CPU V149 integration test against frozen MATD3/MASAC full source."""
from pathlib import Path
import os,sys,json,torch,tempfile
ROOT=Path(__file__).resolve().parents[2]/"source"
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC
from uav_network.algorithms.baselines.v149_per_coordinate_adam import PerCoordinateAdam
torch.set_num_threads(2)
cfg=load_learner_config(str(ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"))
B,N,D=8,6,553
def make(alive=True):
 o=torch.randn(B,N,D)*0.02
 o[:,:,9]=float(alive);o[:,:,-3:]=torch.tensor([1.,1.,0.])
 return {"observation":o,"next_observation":o.clone(),"state":o.reshape(B,-1).clone(),
 "next_state":o.reshape(B,-1).clone(),"continuous":torch.zeros(B,N,2),
 "reward":torch.rand(B),"terminated":torch.zeros(B)}
torch.manual_seed(44)
m=CanonicalContinuousMASAC(cfg,D,N*D,"cpu")
assert isinstance(m.alpha_opt,PerCoordinateAdam)
for _ in range(3):m.update(make(True))
a=m.log_alpha.detach().clone()
st=m.alpha_opt.state[m.log_alpha]
t0=st["step_per_agent"].clone()
mom0=st["exp_avg"].clone();v0=st["exp_avg_sq"].clone()
for _ in range(100):m.update(make(False))
assert torch.equal(m.log_alpha.detach(),a),"alpha drift after all-dead"
for k,old in (("step_per_agent",t0),("exp_avg",mom0),("exp_avg_sq",v0)):
 assert torch.equal(st[k],old),"optimizer drift "+k
mixed=make(True)
mixed["observation"][:,0,9]=0
mixed["next_observation"][:,0,9]=0
mixed["state"]=mixed["observation"].reshape(B,-1)
mixed["next_state"]=mixed["next_observation"].reshape(B,-1)
b=m.log_alpha.detach().clone();t=m.alpha_opt.state[m.log_alpha]["step_per_agent"].clone()
m.update(mixed)
assert m.log_alpha[0].item()==b[0].item()
assert int(st["step_per_agent"][0])==int(t[0])
assert torch.all(st["step_per_agent"][1:]==t[1:]+1)
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/"masked.pt";m.save(p);loaded=CanonicalContinuousMASAC.load(p,device="cpu")
 assert torch.equal(loaded.log_alpha.detach(),m.log_alpha.detach())
 for key in ("exp_avg","exp_avg_sq","step_per_agent"):
  assert torch.equal(loaded.alpha_opt.state[loaded.log_alpha][key],m.alpha_opt.state[m.log_alpha][key])
print("V149_REAL_PYTORCH_CPU_INTEGRATION_PASS","alpha_step_per_uav",st["step_per_agent"].tolist())
