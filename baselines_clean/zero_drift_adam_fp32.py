"""Track2: device-maskable FP32 Adam with exact no-momentum-drift per UAV.

No CUDA/CPU scalar transfers during step(); independent actor tensors have first
axis N and independent per-agent optimizer moment/step state. The shared variant
uses scalar step/mask. This is a correctness implementation, not a fused CUDA
benchmark; record its speed overhead before choosing a T4 training default.
"""
from __future__ import annotations
from typing import Iterable
import torch

def validate_adam_clock_v421(step,expected):
    if not isinstance(step,torch.Tensor) or tuple(step.shape)!=expected:
        raise ValueError('Track2 masked Adam optimizer checkpoint step shape incompatible')
    if (step.dtype not in (torch.int64,torch.float32)
            or not bool(torch.isfinite(step).all()) or bool((step<0).any())):
        raise ValueError('Invalid masked Adam checkpoint clock dtype/shape/value')
    if step.is_floating_point() and (bool((step!=step.trunc()).any()) or bool((step>=2**24).any())):
        raise ValueError('Legacy Adam clock is fractional or saturated; exact count unavailable')


class ZeroDriftMaskedAdamFP32(torch.optim.Optimizer):
    """Like torch Adam when all masks true; zero state/parameter drift otherwise.

    `active` is a device-resident bool scalar (shared) or (N,) per-agent vector.
    Uses ordinary Adam epsilon placement `sqrt(v_hat) + eps`; not AdamW.
    """
    def __init__(self,params:Iterable[torch.nn.Parameter],*,lr:float=3e-4,
                 betas:tuple[float,float]=(0.9,0.999),eps:float=1e-8,
                 num_agents:int=0):
        if not isinstance(num_agents,int) or num_agents<0:raise ValueError('num_agents must be >=0')
        if lr<0 or eps<=0 or not 0<=betas[0]<1 or not 0<=betas[1]<1:
            raise ValueError('invalid Adam hyperparameters')
        self.num_agents=num_agents
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps))
        for group in self.param_groups:
            for p in group['params']:
                if p.dtype != torch.float32:
                    raise ValueError('Track2 masked Adam requires FP32 model tensors')
                if num_agents and (p.ndim<1 or p.shape[0]!=num_agents):
                    raise ValueError('Independent actor tensor must have first axis N')
                st=self.state[p]
                st['step']=torch.zeros((num_agents,) if num_agents else (),dtype=torch.int64,device=p.device)
                st['exp_avg']=torch.zeros_like(p,memory_format=torch.preserve_format)
                st['exp_avg_sq']=torch.zeros_like(p,memory_format=torch.preserve_format)

    @torch.no_grad()
    def step(self,active:torch.Tensor)->None:
        if not isinstance(active,torch.Tensor) or active.dtype!=torch.bool:
            raise TypeError('active must be a device-side bool torch.Tensor')
        expected=(self.num_agents,) if self.num_agents else ()
        if tuple(active.shape)!=expected:
            raise ValueError(f'active shape expected {expected}, got {tuple(active.shape)}')
        for group in self.param_groups:
            lr,beta,eps=group['lr'],group['betas'],group['eps']
            b1,b2=beta
            for p in group['params']:
                if p.grad is None:continue
                if p.grad.is_sparse:raise RuntimeError('Sparse grads not supported')
                if active.device!=p.device:raise ValueError('active mask must be on model device')
                st=self.state[p]
                mask=active.reshape((self.num_agents,)+(1,)*(p.ndim-1)) if self.num_agents else active
                g=torch.where(mask,p.grad,torch.zeros_like(p.grad))
                m=st['exp_avg'];v=st['exp_avg_sq'];old_step=st['step']
                new_step=old_step+1
                clock_fp32=new_step.to(dtype=torch.float32)
                next_m=b1*m+(1.-b1)*g
                next_v=b2*v+(1.-b2)*g.square()
                bc1=1.-torch.pow(torch.full_like(clock_fp32,b1),clock_fp32)
                bc2=1.-torch.pow(torch.full_like(clock_fp32,b2),clock_fp32)
                bc_view=(self.num_agents,)+(1,)*(p.ndim-1) if self.num_agents else ()
                m_hat=next_m/bc1.clamp_min(1.e-12).reshape(bc_view)
                v_hat=next_v/bc2.clamp_min(1.e-12).reshape(bc_view)
                new_p=p-lr*m_hat/(v_hat.sqrt()+eps)
                p.copy_(torch.where(mask,new_p,p))
                m.copy_(torch.where(mask,next_m,m))
                v.copy_(torch.where(mask,next_v,v))
                old_step.copy_(torch.where(active,new_step,old_step))

    def load_state_dict(self,state_dict:dict)->None:
        """Fail closed on pre-Track2 Adam states with incorrect per-agent steps.

        Historical unmasked independent Adam had a scalar step; silently
        interpreting it as per-agent is mathematically invalid after a dead UAV.
        """
        saved_groups=state_dict.get('param_groups',[])
        if len(saved_groups)==len(self.param_groups):
            for s_group,l_group in zip(saved_groups,self.param_groups):
                s_params=s_group.get('params',[])
                l_params=l_group['params']
                if len(s_params)==len(l_params):
                    for index,p in zip(s_params,l_params):
                        st=state_dict.get('state',{}).get(index)
                        if st is None:continue
                        expected=(self.num_agents,) if self.num_agents else ()
                        validate_adam_clock_v421(st.get('step'),expected)
                        for name in ('exp_avg','exp_avg_sq'):
                            val=st.get(name)
                            if not isinstance(val,torch.Tensor) or tuple(val.shape)!=tuple(p.shape):
                                raise ValueError(f'Track2 optimizer checkpoint {name} shape incompatible')
        else:
            for group in saved_groups:
                for index in group.get('params',[]):
                    st=state_dict.get('state',{}).get(index)
                    if st is None:continue
                    expected=(self.num_agents,) if self.num_agents else ()
                    validate_adam_clock_v421(st.get('step'),expected)
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for p in group['params']:
                st=self.state.get(p,{})
                for name in ('exp_avg','exp_avg_sq'):
                    if name not in st or tuple(st[name].shape)!=tuple(p.shape):
                        raise ValueError(f'Track2 optimizer checkpoint {name} shape incompatible')
                # torch's generic Adam loader keeps non-capturable clocks on
                # CPU. This optimizer uses its clock in device-side masks.
                st['step']=st['step'].to(device=p.device,dtype=torch.int64)
