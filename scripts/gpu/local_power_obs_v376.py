"""V376 strict local-Actor observation pruning for fixed radio powers.

Canonical V375 source layout (before pruning):
  [... local sensing / obstacles / optionally decoded HELLO pose...,
   mission/action mask3, previous P_HELLO1, previous P_DATA1,
   8-way DSDV recipient mask]
Use only non-oracle observed fields; never delete 8-way one-hop route mask.
Learned HELLO/DATA both: 60D/90D stay; fixed both: remove two constants
to 58D/88D; fixed HELLO, learned DATA: remove one to 59D/89D.
Physical radio control and critic executed action ABI remains 4D.
"""
from __future__ import annotations
import torch

BASE_DIMS=(60,90,95,91)
POWER_MODES=("learned_both","fixed_hello_learn_data","fixed_both_learn_route")
REMOVED={"learned_both":0,"fixed_hello_learn_data":1,"fixed_both_learn_route":2}

def actor_obs_dim_v376(base_obs_dim:int,power_mode:str,*,prune:bool=True)->int:
    if type(base_obs_dim) is not int or base_obs_dim not in BASE_DIMS:
        raise ValueError("V376 observation source must be 60D,90D,95D")
    if power_mode not in POWER_MODES:
        raise ValueError("V376 only supports three actually-trainable MATD3 modes")
    if base_obs_dim==91 and power_mode!="learned_both":
        raise ValueError('V395 91D ACK prior cannot use fixed power pruning')
    return base_obs_dim-(REMOVED[power_mode] if prune else 0)

def prune_fixed_radio_obs_v376(obs:torch.Tensor,power_mode:str,*,strict:bool|None=None)->torch.Tensor:
    if not isinstance(obs,torch.Tensor) or obs.ndim!=3 or obs.shape[1]!=6 or obs.shape[2] not in (*BASE_DIMS,96):
        raise ValueError("V376 requires canonical (E,6,60|90|91|95|96) observed schema")
    if power_mode not in POWER_MODES:
        raise ValueError("Unknown V376 radio learning mode")
    if strict is None:
        strict=obs.device.type=='cpu'
    if strict and not bool(torch.isfinite(obs).all()):
        raise ValueError("Non-finite V376 observation")
    if obs.shape[2] in (91,96) and power_mode!="learned_both":
        raise ValueError("V392 ACK prior is incompatible with fixed power pruning")
    if power_mode=="learned_both":
        return obs.contiguous()
    # MUST preserve obs[...,9] alive flag and exact final 8D recipient
    # mask. Source slots [-10] HELLO and [-9] DATA are the only discarded.
    # This is valid only if corresponding radio heads are fixed and world
    # really executes the same constant power on every active UAV.
    leading=obs[...,:-10]
    route_mask=obs[...,-8:]
    if power_mode=="fixed_both_learn_route":
        return torch.cat((leading,route_mask),dim=-1).contiguous()
    return torch.cat((leading,obs[...,-9:-8],route_mask),dim=-1).contiguous()
