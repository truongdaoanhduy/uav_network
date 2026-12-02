"""V211 *fixed*, invertible, map-only observation wrappers for pure vanilla CTDE baselines.

All model inputs, critic state, replay entries, actor-only checkpoint evaluation
and probes MUST use the same transform. The V157 environment and algos are frozen.

raw:            identity
map_affine:     exactly the user's hypothesis: 2*x - 1 over 500 map features
reference_center: subtract known initial values (1) from unknown and AoI;
                  all other 353 features remain byte-exact. No dataset fit.

The last three action-mask bits [550:553] are NEVER modified.
Index 549 is saved GCS distance, moved from raw index 9 by encoder.
The mask is ABI, not a
real-valued feature; a naive transform of the entire 553D obs breaks legality.
"""
from __future__ import annotations
import torch

MODES=('raw','map_affine','reference_center')
SUPPORTED_MODES=MODES+('semantic_minmax','semantic_centered')
OBS_DIM=553
MAP_BEG,MAP_END=14,514
UNKNOWN_BEG,AOI_END=214,414

def transform(obs:torch.Tensor,mode:str)->torch.Tensor:
    if mode not in SUPPORTED_MODES:raise ValueError('Unknown V211 preprocessing '+str(mode))
    if obs.shape[-1]!=OBS_DIM:raise ValueError('V157 observation must have 553 features')
    if not obs.is_floating_point():raise TypeError('V211 expects float observation')
    if mode=='raw':return obs
    if mode in ('semantic_minmax','semantic_centered'):
        from scripts.gpu.v216_semantic_scale import transform as semantic_transform
        return semantic_transform(obs,mode)
    out=obs.clone()
    if mode=='map_affine':
        out[...,MAP_BEG:MAP_END]=obs[...,MAP_BEG:MAP_END]*2.0-1.0
    elif mode=='reference_center':
        out[...,UNKNOWN_BEG:AOI_END]=obs[...,UNKNOWN_BEG:AOI_END]-1.0
    return out

def inverse(obs:torch.Tensor,mode:str)->torch.Tensor:
    if mode not in SUPPORTED_MODES:raise ValueError('Unknown V211 preprocessing '+str(mode))
    if obs.shape[-1]!=OBS_DIM:raise ValueError('V157 observation must have 553 features')
    if mode=='raw':return obs
    if mode in ('semantic_minmax','semantic_centered'):
        from scripts.gpu.v216_semantic_scale import inverse as semantic_inverse
        return semantic_inverse(obs,mode)
    out=obs.clone()
    if mode=='map_affine':out[...,MAP_BEG:MAP_END]=(obs[...,MAP_BEG:MAP_END]+1.0)*0.5
    else:out[...,UNKNOWN_BEG:AOI_END]=obs[...,UNKNOWN_BEG:AOI_END]+1.0
    return out


def bind_learner(learner,args,result:dict):
    """Bind immutable preprocessing metadata before V176 actor-bank snapshot step0."""
    mode=args.v211_observation_transform
    if mode not in SUPPORTED_MODES:raise ValueError('Invalid learner observation mode')
    learner.v211_observation_transform=mode
    result['v211_observation_transform']=mode
    result['v211_transform_applied_to_actor_critic_replay']=(mode!='raw')
    return learner
