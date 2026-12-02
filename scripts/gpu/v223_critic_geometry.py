"""Read-only live Critic geometry, no learner modifications.

Measures dQ/dstate (3318D) versus dQ/dagent_action (2D) with both global norm
and per-coordinate RMS; central finite differences of ReLU Q on action lines
show whether it is indeed affine over the full range rather than merely a.e.
"""
import torch
def diagnostics(learner,batch,*,num=8):
 device=learner.device
 state=torch.as_tensor(batch['state'][:num],device=device,dtype=torch.float32).detach()
 action=torch.as_tensor(batch['continuous'][:num],device=device,dtype=torch.float32).detach()
 assert tuple(state.shape)==(num,learner.state_dim)
 assert tuple(action.shape)==(num,6,2)
 out=[]
 for i in range(learner.num_uavs):
  ss=state.clone().requires_grad_(True)
  aa=action.clone().requires_grad_(True)
  qin=torch.cat((ss,aa.reshape(num,-1)),dim=-1)
  q=learner.critics_q1[i](qin).squeeze(-1)
  gs,ga=torch.autograd.grad(q.sum(),(ss,aa))
  own=ga[:,i,:]
  others=torch.cat((ga[:,:i,:],ga[:,i+1:,:]),dim=1)
  s_rms=float(gs.square().mean().sqrt())
  a_rms=float(own.square().mean().sqrt())
  s_total=float(gs.norm(dim=-1).mean())
  a_total=float(own.norm(dim=-1).mean())
  other_a_rms=float(others.square().mean().sqrt())
  with torch.no_grad():
   vals=[]
   for x in torch.linspace(-1.,1.,17,device=device):
    trial=action.clone();trial[:,i,0]=x
    joined=torch.cat((state,trial.reshape(num,-1)),dim=-1)
    vals.append(learner.critics_q1[i](joined).squeeze(-1))
   v=torch.stack(vals)
   curvature=v[2:]-2*v[1:-1]+v[:-2]
   # A non-zero second difference along an interval proves piecewise affine
   # Q is NOT globally affine along that tested line. It is not Hessian at a point.
   kink_threshold=1e-5
   kink_frac=float((curvature.abs()>kink_threshold).float().mean())
   kink_max=float(curvature.abs().max())
  out.append(dict(agent=i,state_grad_rms=s_rms,own_action_grad_rms=a_rms,
      gradient_rms_ratio_action_over_state=a_rms/(s_rms+1e-12),
      state_grad_total=s_total,own_action_grad_total=a_total,
      gradient_total_ratio_action_over_state=a_total/(s_total+1e-12),
      other_agent_action_grad_rms=other_a_rms,
      finite_difference_kink_fraction=kink_frac,finite_difference_curvature_max=kink_max,
      sampled_action_coord_range=[-1.,1.],num_line_samples=17))
 return dict(update=learner.updates,states=num,gradient_metrics=out,
  principle='ReLU Q Hessian zero almost everywhere but not globally affine; kink evidence is finite difference, not full Hessian proof')
