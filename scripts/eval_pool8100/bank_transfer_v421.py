"""Stage canonical GPU-generated banks on the host; allocate no reference GPU world on restore."""
import copy
from dataclasses import asdict
import weakref

import torch
import warp as wp

from scripts.eval_pool8100.seeded_worlds_v421 import IndependentSensorLaunch
from scripts.eval_pool8100.seed_metadata_v421 import PROTOCOL
from scripts.eval_pool8100.worlds import PairedSensorLaunch

SCHEMA='V421_HOST_SEED_BANK_1'
ADAPTER_FIELDS=('prior_hello','prior_data','prior_ack','_prev_retry')


def _contract(world):
    return {k:v for k,v in asdict(world.params).items() if k not in ('envs','device')}


def capture_bank_snapshot(bank,*,identity=None):
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    return dict(schema=SCHEMA,cohort_size=bank.num_envs,horizon=bank.horizon,
        seed=bank._init_seed,source_device=str(bank.device),world_contract=_contract(bank.world),
        identity=copy.deepcopy(identity),
        array_payloads={k:torch.from_numpy(v.numpy().copy()) for k,v in world_arrays(bank.world).items()},
        adapter_payloads={k:(getattr(bank,k).detach().cpu().clone() if getattr(bank,k) is not None else None)
                          for k in ADAPTER_FIELDS})


@torch.no_grad()
def restore_bank_snapshot(pool,snapshot):
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    size=snapshot.get('cohort_size')
    if (snapshot.get('schema')!=SCHEMA or type(size) is not int or size<1
            or pool.num_envs%size or snapshot.get('horizon')!=pool.horizon
            or snapshot.get('source_device')!=str(pool.device)
            or snapshot.get('seed')!=pool._init_seed
            or snapshot.get('world_contract')!=_contract(pool.world)
            or hasattr(pool,'_host_seed_snapshot_v421')):
        raise ValueError('Invalid host seed-bank layout/device/scientific contract')
    repeats=pool.num_envs//size
    identity=copy.deepcopy(snapshot.get('identity'))
    if identity is not None:
        seeds=identity.get('case_seeds');hashes=identity.get('case_map_sha256')
        if (identity.get('protocol')!=PROTOCOL or not isinstance(seeds,list) or len(seeds)!=size
                or any(type(s) is not int or not 0<=s<2**31 for s in seeds)
                or len(set(seeds))!=size or not isinstance(hashes,list) or len(hashes)!=size
                or len(set(hashes))!=size):
            raise ValueError('Invalid independent seed identity in host snapshot')
    target=world_arrays(pool.world);source=snapshot.get('array_payloads')
    adapters=snapshot.get('adapter_payloads')
    if not isinstance(source,dict) or source.keys()!=target.keys():
        raise ValueError('Host seed-bank array ABI changed')
    if not isinstance(adapters,dict) or set(adapters)!=set(ADAPTER_FIELDS):
        raise ValueError('Host seed-bank adapter ABI changed')
    # Validate the complete payload before reset/copy can mutate any destination.
    for key,dst in target.items():
        src=source[key];view=wp.to_torch(dst)
        expected=tuple(src.shape) if key=='world/legal' and isinstance(src,torch.Tensor) else (
            (src.shape[0]*repeats,*src.shape[1:]) if isinstance(src,torch.Tensor) and src.ndim else None)
        if (not isinstance(src,torch.Tensor) or src.device.type!='cpu' or not src.is_contiguous()
                or src.dtype!=view.dtype or expected!=tuple(view.shape)):
            raise ValueError('Invalid host seed-bank tensor: '+key)
    for key in ADAPTER_FIELDS:
        src,dst=adapters[key],getattr(pool,key)
        if (src is None)!=(dst is None):raise ValueError('Host adapter field changed: '+key)
        if src is not None and (not isinstance(src,torch.Tensor) or src.device.type!='cpu'
                or src.dtype!=dst.dtype or (src.shape[0]*repeats,*src.shape[1:])!=tuple(dst.shape)):
            raise ValueError('Invalid host adapter tensor: '+key)
    pool.reset(seed=snapshot['seed'])
    with pool._warp_scope():
        for key,dst in target.items():
            src=wp.array(source[key].numpy(),dtype=dst.dtype,device='cpu')
            if key=='world/legal':
                wp.copy(dst,src)
            else:
                rows=src.shape[0]
                for i in range(repeats):wp.copy(dst[i*rows:(i+1)*rows],src)
        for key,src in adapters.items():
            if src is not None:getattr(pool,key).copy_(src.repeat(repeats,*([1]*(src.ndim-1))))
        from zhang_xue.gpu.gcs_ds_cache_v407 import reset_ds_cache_state_v412
        reset_ds_cache_state_v412(pool.world,wp.full(pool.num_envs,1,dtype=wp.uint8,device=pool.world.device))
    pool._fresh_from_init=True;pool._init_seed=snapshot['seed']
    if identity is not None:
        identity['cohort_repeats']=repeats
        pool.world._launch=IndependentSensorLaunch(pool.world,identity['case_seeds']*repeats)
        pool._independent_seed_bank_v421=identity
        original_reset=weakref.WeakMethod(pool.reset);consumed=False
        def reset(*,seed=None):
            nonlocal consumed
            if consumed or seed not in (None,snapshot['seed']):
                raise RuntimeError('A prepared independent bank supports one rollout')
            consumed=True
            return original_reset()(seed=snapshot['seed'])
        pool.reset=reset
    else:pool.world._launch=PairedSensorLaunch(pool.world,size)
    pool._host_seed_snapshot_v421=dict(cohort_size=size,source_device=snapshot['source_device'])
    return identity
