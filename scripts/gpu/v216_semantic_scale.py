"""V216 opt-in, analytic, fixed-scale OBS preprocessing with no learned stats.

Compatible with Gymnasium-style fixed rescaling and IsaacLab per-feature scale.
Operates on the 553-D concatenated actor observation (also on replay and critic
state via v211 preprocess). The three action ABI mask bits at indices 550:553 are not scaled.
Index 549 is SAVED GCS distance, not a mask bit.

Preserves 0/1 flag/onehot sparsity. Range scaling handles HELLO relative velocity
and range: these are the true raw dimensions that can exceed +/-1 at some steps.
No clipping, no running moments, no hidden state, FP32 CUDA differentiability.
"""
from __future__ import annotations
import math
import torch

OBS_DIM=553
ROOT2=math.sqrt(2.0)
MODES=("semantic_minmax","semantic_centered")
CONTINUOUS_01_TELEM=(0,1,4,6,11,12,13)
HELLO_BEG=514
HELLO_COUNT=5
HELLO_STRIDE=7

def transform(obs:torch.Tensor,mode:str)->torch.Tensor:
    if mode not in MODES: raise ValueError('Unknown V216 mode')
    if obs.shape[-1]!=OBS_DIM or not obs.is_floating_point():
        raise ValueError('Expected float V157 553-D observation')
    if obs.dtype!=torch.float32:raise ValueError('V216 requires FP32')
    out=obs.clone()
    # Every mode: normalize absolute position to signed [-1,1], while
    # preserving already signed velocities/GCS-relative coordinates.
    out[...,0:2]=obs[...,0:2]*2.0-1.0
    # Encoded index 9 is ALIVE (0/1). Raw GCS distance was moved
    # to index 549 by encode_actor_input_torch; scale only the saved distance.
    out[...,549]=obs[...,549]/ROOT2
    # HELLO: relative velocity between two UAVs normalized by vmax may be ±2;
    # HELLO distance between corners can be sqrt(2), not necessarily <= 1.
    for rank in range(HELLO_COUNT):
        off=HELLO_BEG+HELLO_STRIDE*rank
        out[...,off+2:off+4]=obs[...,off+2:off+4]*0.5
        out[...,off+6]=obs[...,off+6]/ROOT2
    if mode=="semantic_minmax":
        # Convert dense [0,1] TELEMETRY continuous channels to [-1,1].
        # Do not touch binary (radio/route), one-hot 100-cell location, peer
        # presence flags, or communication mask -- valid 0 stays 0.
        for i in CONTINUOUS_01_TELEM:
            if i not in (0,1):
                out[...,i]=obs[...,i]*2.0-1.0
        # Four 100-cell maps (m_T,m_F,m_U,Age), each physically [0,1].
        out[...,14:414]=obs[...,14:414]*2.0-1.0
    elif mode=="semantic_centered":
        # In an unknown/never-visited world, m_U and age start at 1:
        # map both to 0 (rather than introducing 200 dense negative entries).
        out[...,214:414]=obs[...,214:414]-1.0
    return out

def inverse(inp:torch.Tensor,mode:str)->torch.Tensor:
    if mode not in MODES:raise ValueError('Unknown V216 mode')
    if inp.shape[-1]!=OBS_DIM or inp.dtype!=torch.float32:
        raise ValueError('Expected FP32 V157 553-D observation')
    out=inp.clone()
    out[...,0:2]=(inp[...,0:2]+1.0)*0.5
    out[...,549]=inp[...,549]*ROOT2
    for rank in range(HELLO_COUNT):
        off=HELLO_BEG+HELLO_STRIDE*rank
        out[...,off+2:off+4]=inp[...,off+2:off+4]*2.0
        out[...,off+6]=inp[...,off+6]*ROOT2
    if mode=="semantic_minmax":
        for i in CONTINUOUS_01_TELEM:
            if i not in (0,1):
                out[...,i]=(inp[...,i]+1.0)*0.5
        out[...,14:414]=(inp[...,14:414]+1.0)*0.5
    elif mode=="semantic_centered":
        out[...,214:414]=inp[...,214:414]+1.0
    return out
