"""Detached FP32 statistics; no RNG draws, parameter writes or host reads."""
import torch


def critic_diagnostics(q1,q2,target,weight,grad_norm):
    with torch.no_grad():
        denom=weight.sum().clamp_min(1.)
        result={
            'td_error_abs_mean':(((q1-target).abs()+(q2-target).abs())*.5*weight).sum()/denom,
            'q_gap_abs_mean':((q1-q2).abs()*weight).sum()/denom,
        }
        for key,value in (('q1_mean',q1),('q2_mean',q2),('target_q_mean',target)):
            result[key]=(torch.where(weight>0,value,0.)*weight).sum()/denom
        result['critic_valid_samples']=weight.sum()
        if grad_norm is not None:
            result.update(critic_grad_norm=grad_norm.detach().mean(),
                          critic_grad_norm_max=grad_norm.detach().max())
        return result


def policy_diagnostics(raw,action,alive,grad_norm=None,disc=None,*,p_min_w=.025,p_max_w=.1):
    with torch.no_grad():
        weights=alive.to(torch.float32)
        denom=weights.sum().clamp_min(1.)
        result={'pre_tanh_sat_frac':((raw[...,:2].abs()>0.99505475).float()*weights[...,None]).sum()/(2*denom),
                'xy_action_abs_mean':(action[...,:2].abs()*weights[...,None]).sum()/(2*denom)}
        mean=(action[...,:2]*weights[...,None]).sum((0,1))/denom
        var=((action[...,:2]-mean).square()*weights[...,None]).sum((0,1))/denom
        result['xy_action_std']=var.mean().sqrt()
        for i,label in enumerate(('hello','data','ack'),start=2):
            if i<action.shape[-1]:
                watts=p_min_w+(action[...,i]+1.)*(.5*(p_max_w-p_min_w))
                result['rf_'+label+'_power_w']=(watts*weights).sum()/denom
        if grad_norm is not None:
            result.update(actor_grad_norm=grad_norm.detach().mean(),actor_grad_norm_max=grad_norm.detach().max())
        if disc is not None:
            result['silent_action_frac']=((disc==0).float()*weights).sum()/denom
        return result
