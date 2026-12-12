"""V370 opt-in Actor input compacting for HELLO90 and HELLO110.

Source obs95 layout: [local/obstacle47, peer5x7(35), action3+local2+mask8].
- 90D: remove per-peer derived distance, keep all other HELLO pose/velocity.
- 60D: remove entire 35D peer block for DSDV90 which has no peer pose.
"""
from __future__ import annotations
import torch

def _validate(obs,*,strict:bool=True):
    if not isinstance(obs,torch.Tensor) or obs.ndim!=3 or obs.shape[1]!=6 or obs.shape[2] not in (95,96):
        raise ValueError('V370 compacting requires (B,6,95|96) observation')
    if strict and not bool(torch.isfinite(obs).all()):
        raise ValueError('Non-finite source observation')

def compact_peer_distance_v370(obs:torch.Tensor,*,strict:bool=True)->torch.Tensor:
    _validate(obs,strict=strict)
    peers=obs[...,47:82].reshape(obs.shape[0],6,5,7)
    return torch.cat((obs[...,:47],
        peers[...,:6].reshape(obs.shape[0],6,30),obs[...,82:]),dim=-1).contiguous()

def compact_no_peer_v370(obs:torch.Tensor)->torch.Tensor:
    _validate(obs)
    # This is legal only for DSDV90: no peer telemetry may have been observed.
    # The caller enforces that invariant based on actual RF frame profile.
    return torch.cat((obs[...,:47],obs[...,82:]),dim=-1).contiguous()
