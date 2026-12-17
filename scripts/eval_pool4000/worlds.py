"""Replicate a canonical world bank without changing geometry or random streams.

Network and physics are batched across the full pool. The sole step-time
counter-keyed sensor uses cohort-local views, retaining its original world
index. No kernel, seed formula, or scientific source is changed.
"""
import torch
import warp as wp

SENSOR_KERNELS=frozenset(('_sense_visible_v79','_sense_visible_v249',
                          '_sense_visible_radius_v267'))


def _view(array,start,count):
    return array[start:start+count]


def _sensor_cohort_args(args,start,size,total):
    state=args[0]
    local=state._cls()
    # Keep every field: Warp structs are an explicit complete buffer ABI.
    for name in state._cls.vars:
        array=getattr(state,name)
        if not isinstance(array,wp.array):
            raise ValueError('Unexpected non-array network state field: '+name)
        if array.ptr:
            if array.shape[0]!=total:
                raise ValueError('Network state is not world-indexed: '+name)
            setattr(local,name,_view(array,start,size))
        else:setattr(local,name,array)
    local_args=[local]
    for i,value in enumerate(args[1:],1):
        if isinstance(value,wp.array):
            stride=int(args[10]) if i==8 else 1  # buildings[e*b_stride+k]
            if value.shape[0]!=total*stride:
                raise ValueError('Unexpected sensor array shape')
            value=_view(value,start*stride,size*stride)
        local_args.append(value)
    return local_args


class PairedSensorLaunch:
    def __init__(self,world,cohort_size):
        self.original=world._launch
        self.total=world.envs
        self.size=cohort_size
        self.cache={}
        self.sensor_calls=0

    def __call__(self,kernel,dim,args):
        if kernel.key not in SENSOR_KERNELS:
            return self.original(kernel,dim,args)
        if tuple(dim)!=(self.total,6):raise ValueError('Unexpected sensor launch dimensions')
        # Arguments/scalars are stable for this fixed, no-reset rollout.
        key=kernel.key
        if key not in self.cache:
            self.cache[key]=[_sensor_cohort_args(args,start,self.size,self.total)
                for start in range(0,self.total,self.size)]
        for local_args in self.cache[key]:
            self.original(kernel,(self.size,6),local_args)
        self.sensor_calls+=1


@torch.no_grad()
def prepare_paired_pool(pool,reference,cohort_size):
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    if (reference.num_envs!=cohort_size or pool.num_envs%cohort_size
            or pool.horizon!=reference.horizon or pool.device!=reference.device):
        raise ValueError('Invalid paired Warp pool shape/device/horizon')
    # reset() first consumes the canonical freshly initialized seeded bank.
    reference.reset(seed=reference._init_seed)
    pool.reset(seed=reference._init_seed)
    source,target=world_arrays(reference.world),world_arrays(pool.world)
    if source.keys()!=target.keys():raise ValueError('Paired world array ABI mismatch')
    copies=pool.num_envs//cohort_size
    with pool._warp_scope():
        for key,src in source.items():
            dst=target[key]
            if key=='world/legal':
                if src.shape!=dst.shape:raise ValueError('Global legal-cell layout mismatch')
                wp.copy(dst,src)
                continue
            stride=(reference.world.b_stride if key=='world/build_wp' else
                    reference.world.bo_stride if key=='world/blackout_wp' else 1)
            rows=cohort_size*stride
            if src.shape[0]!=rows or dst.shape!=(rows*copies,*src.shape[1:]) or src.dtype!=dst.dtype:
                raise ValueError('Unrecognized per-world layout: '+key)
            for i in range(copies):wp.copy(_view(dst,i*rows,rows),src)
        for name in ('prior_hello','prior_data','prior_ack','_prev_retry'):
            src,dst=getattr(reference,name),getattr(pool,name)
            if src is not None:dst.copy_(src.repeat(copies,*([1]*(src.ndim-1))))
        from zhang_xue.gpu.gcs_ds_cache_v407 import reset_ds_cache_state_v412
        reset_ds_cache_state_v412(pool.world,
            wp.full(pool.num_envs,1,dtype=wp.uint8,device=pool.world.device))
    pool.world._launch=PairedSensorLaunch(pool.world,cohort_size)
    # evaluate_vectorized calls reset; consume replicated initial state once.
    pool._fresh_from_init=True
    pool._init_seed=reference._init_seed
