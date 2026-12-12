"""Read-only layer and Q-gradient probes; no optimizer or RNG side effects."""
import torch
from torch import nn
from .common import frozen,masked_mean


def active_mask(agent,data):
    raw=data['obs'];valid=data.get('valid_mask',torch.ones(raw.shape[0],dtype=torch.bool))
    if valid.ndim==1:valid=valid[:,None]
    return agent.alive(raw)&valid.bool()


@torch.no_grad()
def hidden_report(agent,data):
    raw=data['obs'];active=active_mask(agent,data);norm=agent.obs_stats(raw)
    if not active.any():return dict(measured=False)
    inputs=norm[active]
    result=dict(measured=True,input_abs_max=float(inputs.abs().max()),input_mean=float(inputs.mean()),
                input_std=float(inputs.std(unbiased=False)),
                input_at_clip_pct=float((inputs.abs()>=agent.cfg.obs_clip).float().mean()*100),
                normalizer_count=float(agent.obs_stats.count),layers=[])
    for i,net in enumerate(agent.actor.nets):
        h=inputs if agent.cfg.share_actor else norm[:,i][active[:,i]]
        if h.numel()==0:continue
        for index,module in enumerate(net.body):
            pre=h;h=module(h)
            if isinstance(module,(nn.Tanh,nn.ReLU)):
                derivative=1-h.square() if isinstance(module,nn.Tanh) else (pre>0).float()
                r=dict(network=i,module=index,activation=type(module).__name__,pre_abs_max=float(pre.abs().max()),
                       output_abs_mean=float(h.abs().mean()),output_abs_max=float(h.abs().max()),
                       mean_local_derivative=float(derivative.mean()),
                       zero_local_derivative_pct=float((derivative==0).float().mean()*100),
                       near_zero_local_derivative_pct=float((derivative<1e-3).float().mean()*100))
                if isinstance(module,nn.Tanh):r['sat99_pct']=float((h.abs()>.99).float().mean()*100)
                else:r['inactive_on_entire_probe_unit_pct']=float((h==0).all(0).float().mean()*100)
                result['layers'].append(r)
    result['scope']='Actor hidden units on valid/alive observations; local derivative is not the full network Jacobian'
    return result


def q_gradient_report(agent,data,max_batch=64):
    if not all(k in data for k in ('act_cont','reward','next_obs','terminated')):
        return dict(measured=False,reason='Probe has observations only, not joint replay actions')
    b={k:v[:max_batch] for k,v in data.items()}
    with torch.enable_grad(),frozen(agent.critic):
        raw,_,obs,_,replay,_,_,valid=agent.prepare(b)
        if not valid.any():return dict(measured=False,reason='No valid agent samples')
        pi,z,_=agent.policy(raw,sample_route=False)
        q=agent.counterfactual_q(obs,replay,pi)
        loss=-masked_mean(q,valid)
        ga,gz=torch.autograd.grad(loss,(pi,z),retain_graph=True)
        params=list(agent.actor.named_parameters())
        gradients=torch.autograd.grad(loss,[p for _,p in params],allow_unused=True)
        ga=ga[...,:agent.cfg.cont_dim];actions=pi[...,:agent.cfg.cont_dim]
        return dict(measured=True,batch=len(raw),q_loss=float(loss.detach()),
                    mean_abs_dLQ_da=float(ga[valid].abs().mean()),mean_abs_dLQ_dz=float(gz[valid].abs().mean()),
                    outward_q_pressure_pct=float(((ga[valid]*actions[valid])<0).float().mean()*100),
                    actor_parameter_q_gradient_norms={name:float(g.norm()) if g is not None else 0.
                        for (name,_),g in zip(params,gradients)},
                    scope='Q-only masked-mean counterfactual objective, first64 replay rows, deterministic routing; no soft regularizer; autograd.grad does not change .grad or optimizer')
