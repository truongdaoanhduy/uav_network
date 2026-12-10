"""Executed radio-action units and peer telemetry masking."""
import torch
P_MIN=.025
P_MAX=.5
POWER_REF=.1

def normalized_power_w_v365(x:torch.Tensor)->torch.Tensor:
    if not bool(torch.isfinite(x).all()) or bool(((x< -1.000001)|(x>1.000001)).any()):
        raise ValueError('Power action must be finite normalized [-1,1]')
    return (P_MIN+(P_MAX-P_MIN)*(x+1.)/2.).contiguous()


def mask_actor_peer_telemetry_v369(obs:torch.Tensor)->torch.Tensor:
    # Experimental ablation: keep the exact DSDV mask, radio traffic and
    # replay shape, but make all peer pose/velocity slots UNKNOWN to the
    # actor and centralized critic. This must NOT modify the raw network
    # cache or fabricate a 90B HELLO containing telemetry.
    if obs.ndim!=3 or obs.shape[1:]!=(6,95):
        raise ValueError('Expected full 95D V369 actor observation')
    out=obs.clone()
    peers=out[...,47:82].reshape(out.shape[0],6,5,7)
    peers[...,:5]=0.0
    peers[...,5:]=1.0
    return out.contiguous()


