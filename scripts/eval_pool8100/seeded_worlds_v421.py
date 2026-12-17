"""Pack canonical E=1 cases, then simulate all slots together with stable seeds.

Initialization uses the unmodified V420 reset, including geometry, truth,
MAC warmup and RNG. Only the counter-based sensor needs a physical/logical
world-index split during rollout. Training and historical scenario stay intact.
"""
import hashlib

import numpy as np
import torch
import warp as wp

from scripts.eval_pool8100.worlds import SENSOR_KERNELS
from scripts.eval_pool8100.seed_metadata_v421 import PROTOCOL,case_seeds


class IndependentSensorLaunch:
    def __init__(self,world,seeds):
        self.original=world._launch
        self.seeds=wp.array(np.asarray(seeds,dtype=np.int32),dtype=wp.int32,device=world.device)
        self.sensor_calls=0

    def __call__(self,kernel,dim,args):
        if kernel.key not in SENSOR_KERNELS:return self.original(kernel,dim,args)
        from scripts.eval_pool8100.seeded_sensing_v421 import sense_independent_v421
        values=list(args)
        values[11]=self.seeds
        if kernel.key=='_sense_visible_v79':values.extend([50.,0])
        elif kernel.key=='_sense_visible_v249':values.extend([50.,1])
        self.sensor_calls+=1
        return self.original(sense_independent_v421,dim,values)


@torch.no_grad()
def prepare_independent_seed_bank(pool,reference,seeds,*,repeats=1):
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    if (not isinstance(seeds,list) or not seeds or any(type(s) is not int or not 0<=s<2**31 for s in seeds)
            or len(set(seeds))!=len(seeds)):
        raise ValueError('Case seeds must be distinct int32 nonnegative integers')
    if (type(repeats) is not int or repeats<1 or pool.num_envs!=len(seeds)*repeats
            or reference.num_envs!=1 or pool.horizon!=reference.horizon or pool.device!=reference.device):
        raise ValueError('Invalid independent seed-bank layout/device/horizon')
    if hasattr(pool,'_independent_seed_bank_v421'):raise ValueError('Seed bank already installed')
    pool.reset(seed=pool._init_seed)
    reference.reset(seed=seeds[0])
    source,target=world_arrays(reference.world),world_arrays(pool.world)
    if source.keys()!=target.keys():raise ValueError('Independent world array ABI mismatch')
    identities=[]
    for case,seed in enumerate(seeds):
        if case:reference.reset(seed=seed)
        with reference._warp_scope(),pool._warp_scope():
            # Every case is initialized by the exact scalar production reset.
            for key,src in source.items():
                dst=target[key]
                if key=='world/legal':
                    if src.shape!=dst.shape:raise ValueError('Global legal-cell layout mismatch')
                    if case==0:wp.copy(dst,src)
                    continue
                stride=(reference.world.b_stride if key=='world/build_wp' else
                        reference.world.bo_stride if key=='world/blackout_wp' else 1)
                if src.shape[0]!=stride or dst.shape!=(pool.num_envs*stride,*src.shape[1:]) or src.dtype!=dst.dtype:
                    raise ValueError('Unrecognized independent per-world layout: '+key)
                for repeat in range(repeats):
                    start=(repeat*len(seeds)+case)*stride
                    wp.copy(dst[start:start+stride],src)
            for name in ('prior_hello','prior_data','prior_ack','_prev_retry'):
                src,dst=getattr(reference,name),getattr(pool,name)
                if src is not None:
                    for repeat in range(repeats):dst[repeat*len(seeds)+case].copy_(src[0])
        digest=hashlib.sha256()
        for key in ('world/build_wp','world/blackout_wp','buffers/truth'):
            digest.update(key.encode()+b'\0'+source[key].numpy().tobytes())
        identities.append(digest.hexdigest())
    if len(set(identities))!=len(identities):
        raise RuntimeError('Distinct case seeds generated a duplicate initial map; inspect bank')
    with pool._warp_scope():
        from zhang_xue.gpu.gcs_ds_cache_v407 import reset_ds_cache_state_v412
        reset_ds_cache_state_v412(pool.world,wp.full(pool.num_envs,1,dtype=wp.uint8,device=pool.world.device))
    pool.world._launch=IndependentSensorLaunch(pool.world,seeds*repeats)
    pool._fresh_from_init=True;pool._init_seed=seeds[0]
    original_reset=pool.reset
    consumed=False
    def reset(*,seed=None):
        nonlocal consumed
        if consumed or seed not in (None,seeds[0]):
            raise RuntimeError('A prepared independent bank supports one rollout; create a fresh bank')
        consumed=True
        return original_reset(seed=seeds[0])
    pool.reset=reset
    identity=dict(protocol=PROTOCOL,case_seeds=list(seeds),case_map_sha256=identities,
                  canonical_rng_world_index=0,cohort_repeats=repeats)
    pool._independent_seed_bank_v421=identity
    return identity
