"""Checkpoint complete CUDA compact successor ring, not an actor-only checkpoint.

This exact snapshot is NOT a 12h Kaggle resume solution by itself: the runner,
Warp world, optimizers, CUDA RNG and actor bank must also resume atomically.
"""
from __future__ import annotations

from collections.abc import Mapping

CORE_FIELDS=('observation','continuous','destination','reward','terminated')
META_FIELDS=('_kind','_next','_sparse_ref','_pending_ref')

def capture_compact_ring(b):
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    if not isinstance(b,CudaCompactReplay):
        raise TypeError('Only CudaCompactReplay supported')
    # Synchronization needed before writing large mutable CUDA buffers.
    import torch
    if b.device.type=='cuda':torch.cuda.synchronize(b.device)
    def host(t):
        return t.detach().cpu().clone()
    return {
        'format':'V201_CUDA_COMPACT_RING_V1',
        'capacity':int(b.capacity),'envs':int(b.envs),
        'final_capacity':int(b.final_capacity),
        'index':int(b.index),'size':int(b.size),
        'schema':{name:(tuple(val.shape[1:]),str(val.dtype))
                  for name,val in b.data.items()},
        'data':{name:host(val[:b.size]) for name,val in b.data.items()},
        'metadata':{name:host(getattr(b,name)[:b.size]) for name in META_FIELDS},
        'sparse':host(b._sparse[:b._sparse_next]),
        'pending_next':host(b._pending_next),
        'sparse_next':int(b._sparse_next),
        'previous_slots':None if b._previous_slots is None else host(b._previous_slots),
        'free':list(b._free),
        'validated':bool(b._validated),
        'final_obs_peak':int(b.final_obs_peak),
        'rng':host(b.rng.get_state()),
    }


def restore_compact_ring(b,payload):
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    import torch
    if not isinstance(b,CudaCompactReplay) or not isinstance(payload,Mapping):
        raise TypeError('Expected CUDA compact ring and checkpoint dictionary')
    if payload.get('format')!='V201_CUDA_COMPACT_RING_V1':
        raise ValueError('Unknown compact replay snapshot version')
    required=('capacity','envs','final_capacity','index','size','schema','data',
              'metadata','sparse','pending_next','sparse_next','previous_slots',
              'free','validated','final_obs_peak','rng')
    if any(k not in payload for k in required):
        raise ValueError('Incomplete compact ring checkpoint')
    for name,want in [('capacity',b.capacity),('envs',b.envs),
                      ('final_capacity',b.final_capacity)]:
        if type(payload[name]) is not int or payload[name]!=want:
            raise ValueError('Compact replay capacity/env count mismatch: '+name)
    size=payload['size'];idx=payload['index'];sparse_next=payload['sparse_next']
    if not all(type(x) is int for x in (size,idx,sparse_next)):
        raise ValueError('Invalid compact ring counters')
    if not (0<=size<=b.capacity and 0<=idx<b.capacity
            and size%b.envs==0 and idx%b.envs==0
            and 0<=sparse_next<=b.final_capacity):
        raise ValueError('Inconsistent compact replay counters')
    if set(payload['schema'])!=set(b.data) or set(payload['data'])!=set(b.data):
        raise ValueError('Compact replay schema mismatch')
    if set(payload['metadata'])!=set(META_FIELDS):
        raise ValueError('Compact replay metadata schema mismatch')
    for k,t in payload['data'].items():
        expected=(size,*b.data[k].shape[1:])
        if tuple(t.shape)!=expected or t.dtype!=b.data[k].dtype:
            raise ValueError('Replay tensor shape/dtype mismatch: '+k)
        if tuple(payload['schema'][k])!=(tuple(b.data[k].shape[1:]),str(b.data[k].dtype)):
            raise ValueError('Replay schema digest mismatch: '+k)
    for k,t in payload['metadata'].items():
        if t.shape!=(size,) or t.dtype!=getattr(b,k).dtype:
            raise ValueError('Replay metadata shape/dtype mismatch: '+k)
    if payload['sparse'].shape!=(sparse_next,*b._sparse.shape[1:]) or payload['sparse'].dtype!=b._sparse.dtype:
        raise ValueError('Sparse pool schema mismatch')
    if payload['pending_next'].shape!=b._pending_next.shape or payload['pending_next'].dtype!=b._pending_next.dtype:
        raise ValueError('Pending next observation shape/dtype mismatch')
    prev=payload['previous_slots']
    if prev is not None and (prev.shape!=(b.envs,) or prev.dtype!=torch.int64
                             or bool(((prev<0)|(prev>=b.capacity)).any())):
        raise ValueError('Previous vector slot index corrupted')
    free=payload['free']
    if not isinstance(free,list) or any(type(k) is not int or k<0 or k>=sparse_next for k in free) or len(free)!=len(set(free)):
        raise ValueError('Invalid free sparse pool list')
    if payload['rng'].dtype!=torch.uint8 or payload['rng'].ndim!=1:
        raise ValueError('Invalid RNG state')
    if size and bool((payload['metadata']['_kind']>2).any()):
        raise ValueError('Uninitialized compact replay kind in checkpoint')
    if type(payload['validated']) is not bool or type(payload['final_obs_peak']) is not int:
        raise ValueError('Corrupt compact replay validation metadata')
    # Prevalidate before any writes; fail closed on incomplete snapshots.
    for k in CORE_FIELDS:
        b.data[k][:size].copy_(payload['data'][k].to(device=b.device))
    for k in META_FIELDS:
        getattr(b,k)[:size].copy_(payload['metadata'][k].to(device=b.device))
    b._sparse[:sparse_next].copy_(payload['sparse'].to(device=b.device))
    b._pending_next.copy_(payload['pending_next'].to(device=b.device))
    b.rng.set_state(payload['rng'].cpu())
    b.size=size;b.index=idx;b._sparse_next=sparse_next
    b._previous_slots=None if prev is None else prev.to(b.device)
    b._free=list(free)
    b._validated=payload['validated']
    b.final_obs_peak=payload['final_obs_peak']
    if b.device.type=='cuda':torch.cuda.synchronize(b.device)
    return b
