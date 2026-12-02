#!/usr/bin/env python3
"""V229 read-only causal attribution at individual actor layers and Adam updates.
Wraps V228 bounded pilot + original V214 read-only probes. Original project
actor/critic source unchanged; preserves training RNG, loss, optimizers and masks.
"""
import sys,os,runpy,json,importlib.util
from pathlib import Path
ROOT=Path('/workspace/uav_v227_tanh_diagnosis_20261203')
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from torch.nn import functional as F
spec=importlib.util.spec_from_file_location('v228_layerwise','/workspace/v228_gpu8_fp32_layerwise_entrypoint.py')
v228=importlib.util.module_from_spec(spec);spec.loader.exec_module(v228)
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
OUT=Path(os.environ.get('V214_LOG_DIR','/workspace'))
SAVES=frozenset((1,2,4,8,16,32,64,96,128,160,192,256,320,384,448))
orig=IndependentBMMMATD3.update
def stat(t):
 a=t.detach().float()
 return dict(abs_mean=float(a.abs().mean()),mean=float(a.mean()),l2=float(torch.linalg.vector_norm(a)),
   zeros_frac=float((a==0).float().mean()),max_abs=float(a.abs().max()))
def fwd_from_params(obs, params, current=None, override_layer=None):
 # Pure functional evaluation; no parameter changes; counterfactual not additive.
 def values(k):
  if override_layer is not None and k.startswith(str(override_layer)+'.'):
   return params[k]
  if current is not None:return current[k]
  return params[k]
 h1=F.relu(F.linear(obs,values('0.weight'),values('0.bias')))
 h2=F.relu(F.linear(h1,values('2.weight'),values('2.bias')))
 return F.linear(h2,values('4.weight'),values('4.bias'))
def anatomy(self,batch,pre):
 # A strictly read-only fixed replay minibatch and current actor + central critic.
 with torch.enable_grad():
  with torch.no_grad():
   obs=torch.as_tensor(batch['observation'][:32],device=self.device,dtype=torch.float32).detach().clone()
   state=torch.as_tensor(batch['state'][:32],device=self.device,dtype=torch.float32).detach().clone()
   behavior=torch.as_tensor(batch['continuous'][:32],device=self.device,dtype=torch.float32).detach().clone()
  out=[]
  for i,actor in enumerate(self.actors):
   with torch.enable_grad():
    x=obs[:,i].clone().requires_grad_(True)
    p1=actor[0](x);h1=actor[1](p1)
    p2=actor[2](h1);h2=actor[3](p2)
    z=actor[4](h2);a=torch.tanh(z)
    joint=behavior.clone();joint[:,i,:]=a
    q=self.critics_q1[i](torch.cat((state,joint.reshape(len(state),-1)),dim=-1)).squeeze(-1)
    loss=-q.mean()
    stages=[a,z,h2,p2,h1,p1,x]
    g=torch.autograd.grad(loss,stages,retain_graph=False,allow_unused=False)
   dld_a, dld_z=g[:2]
   product=dld_a*(1-a.square())
   assert torch.allclose(dld_z,product,atol=2e-7,rtol=1e-4),(i,float((dld_z-product).abs().max()))
   with torch.no_grad():
    old=pre[i]
    cur={k:v.detach() for k,v in actor.named_parameters()}
    earlier=fwd_from_params(x.detach(),old)
    now=z.detach()
    loss_due_to_layer={}
    for layer in (0,2,4):
     mixed=fwd_from_params(x.detach(),old,cur,override_layer=layer)
     loss_due_to_layer[f'leave_old_linear_{1+layer//2}']=dict(
      abs_new_minus_mixed=float((now-mixed).abs().mean()),
      mean_new_minus_mixed=float((now-mixed).mean()))
    actual_shift=now-earlier
    groups={}
    for layer in (0,2,4):
     tag='linear_'+str(1+layer//2)
     keys=(str(layer)+'.weight',str(layer)+'.bias')
     w=cur[keys[0]]
     dw=cur[keys[0]]-old[keys[0]]
     bias=cur[keys[1]]
     db=bias-old[keys[1]]
     grad=actor[layer].weight.grad
     opt=self.actor_opts[i]
     adam_state=opt.state.get(actor[layer].weight,{})
     m=adam_state.get('exp_avg',None)
     v=adam_state.get('exp_avg_sq',None)
     groups[tag]=dict(weight_norm=float(torch.linalg.vector_norm(w)),
       weight_delta_norm=float(torch.linalg.vector_norm(dw)),
       weight_relative_update=float(torch.linalg.vector_norm(dw)/(torch.linalg.vector_norm(w).clamp_min(1e-10))),
       bias_update_norm=float(torch.linalg.vector_norm(db)),
       weight_training_gradient_norm=float(torch.linalg.vector_norm(grad)) if grad is not None and self.updates%self.policy_delay==0 else None,
       adam_m_l2=float(torch.linalg.vector_norm(m)) if m is not None else None,
       adam_sqrt_v_l2=float(torch.linalg.vector_norm(v.sqrt())) if v is not None else None)
    first=actor[0].weight.detach()
    out.append(dict(agent=i,
      p1=stat(p1),h1=stat(h1),p2=stat(p2),h2=stat(h2),raw_logit=stat(z),
      action=stat(a),action_sat099=float((a.abs()>.99).float().mean()),
      relu1_inactive_fraction=float((p1<=0).float().mean()),
      relu2_inactive_fraction=float((p2<=0).float().mean()),
      gradient_chain={name:stat(t) for name,t in zip(('dL_da','dL_dz','dL_dh2','dL_dp2','dL_dh1','dL_dp1','dL_dx'),g)},
      chain_rule_max_abs_err=float((dld_z-product).abs().max()),
      mean_minusQ=float(loss),old_logit_abs=float(earlier.abs().mean()),
      actual_optimizer_step_mean_abs_logit_change=float(actual_shift.abs().mean()),
      per_linear_counterfactual=loss_due_to_layer,parameter_update=groups))
  return dict(updates=self.updates,actor_updated=(self.updates%self.policy_delay==0),
   loss_probe='NEG_Q1_MEAN_32_REAL_REPLAY_SAMPLES_POST_ACTUAL_LEARNER_UPDATE',
   full_training_batch_size=2048,anatomy_batch_size=32,
   all_6_agent_mean_abs_grad_a=sum(r['gradient_chain']['dL_da']['abs_mean'] for r in out)/len(out),
   all_6_agent_mean_abs_grad_z=sum(r['gradient_chain']['dL_dz']['abs_mean'] for r in out)/len(out),
   all_6_agent_action_sat099=sum(r['action_sat099'] for r in out)/len(out),
   all_6_agent_one_step_delta_z_abs=sum(r['actual_optimizer_step_mean_abs_logit_change'] for r in out)/len(out),
   agents=out)
def monitored(self,batch):
 pre=None
 t=self.updates+1
 if t in SAVES:
  with torch.no_grad():
   pre=[{k:v.detach().clone() for k,v in a.named_parameters()} for a in self.actors]
 result=orig(self,batch)
 if t in SAVES:
  report=anatomy(self,batch,pre)
  target=OUT/'V229_ACTOR_FORWARD_BACKWARD_ADAM_CAUSAL.jsonl'
  with target.open('a') as f:f.write(json.dumps(report,sort_keys=True,allow_nan=False)+'\n')
 return result
IndependentBMMMATD3.update=monitored
if __name__=='__main__':
 sys.argv[0]=str(ROOT/'scripts/gpu/run_v151_episode_rollout.py')
 runpy.run_path(str(ROOT/'scripts/gpu/run_v151_episode_rollout.py'),run_name='__main__')
