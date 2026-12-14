"""CPU one-hop training snapshots, including every owned Warp array and RNG."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import random
import numpy as np
import torch
import warp as wp

VERSION='V383_ONE_HOP_FULL_STATE_CPU_V1'
MODULES=('actors','critic1','critic2','target_actors','target_critic1','target_critic2')

def source_digest():
    root=Path(__file__).resolve().parents[2]
    h=hashlib.sha256()
    for folder in ('scripts/gpu','uav_network/algorithms','research/zhang_xue/src'):
        for p in sorted((root/folder).rglob('*.py')):
            h.update(p.relative_to(root).as_posix().encode()+b'\0'+p.read_bytes())
    return h.hexdigest()

def pack(value):
    if isinstance(value,np.ndarray):
        return {'__numpy_array__':torch.from_numpy(value.copy())}
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:pack(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(pack(v) for v in value)
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    return value

def unpack(value):
    if isinstance(value,dict):
        if set(value)=={'__numpy_array__'}:return value['__numpy_array__'].numpy().copy()
        return {k:unpack(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(unpack(v) for v in value)
    return value

def is_ephemeral_world_key(key: str) -> bool:
    # Observation/reward workspace is derived on demand, never restart state.
    attr = key.rsplit('/', 1)[-1]
    return ('scratch' in attr or attr in
            ('gcs_ds_cache_v407','gcs_tp_active_pre_reward_v407'))


def world_arrays(world):
    result={f'buffers/{k}':v for k,v in world.buffers.items()
            if isinstance(v,wp.array) and not is_ephemeral_world_key(k)}
    result.update({f'network_data/{k}':v for k,v in world.network.data.items() if isinstance(v,wp.array)})
    for label,obj in (('world',world),('network',world.network)):
        result.update({f'{label}/{k}':v for k,v in vars(obj).items() if isinstance(v,wp.array) and not is_ephemeral_world_key(k)})
    return result

def training_contract(world,settings):
    return {'world_params':asdict(world.params),'settings':settings,'source_sha256':source_digest()}

def save_one_hop_checkpoint(path,world,model,replay,contract,progress):
    wdev=str(world.device)
    if not (wdev=='cpu' or wdev=='cuda' or (wdev.startswith('cuda:') and wdev[5:].isdigit())):
        raise ValueError(f'Unsupported checkpoint world device: {wdev!r}')
    state={'version':VERSION,'contract':contract,
        'world':{k:torch.from_numpy(v.numpy().copy()) for k,v in world_arrays(world).items()},
        'model':{'modules':{k:getattr(model,k).state_dict() for k in MODULES},
                 'actors_adam':[o.state_dict() for o in model.actor_opt],
                 'critics_adam':[o.state_dict() for o in model.critic_opt],
                 'updates':model.updates},
        'replay':replay.state_dict(),'progress':pack(progress),
        'torch_rng':torch.random.get_rng_state(),
        'numpy_rng':pack(np.random.get_state()),'python_rng':random.getstate(),
        'cuda_rng':torch.cuda.get_rng_state_all() if (model.device.type=='cuda' or 'cuda' in wdev) else []}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    try:
        torch.save(state,temp);temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

def restore_one_hop_checkpoint(path,world,model,replay,contract):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('version')!=VERSION or saved.get('contract')!=contract:
        raise ValueError('Checkpoint physical/policy/training/source contract mismatch')
    # Validate before restoring model, replay, world or any RNG state. PyTorch
    # otherwise ignores missing devices lazily or fails after a partial restore.
    cuda_rng = saved['cuda_rng']
    if cuda_rng:
        current_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(cuda_rng) != current_count:
            raise ValueError('Checkpoint CUDA RNG device topology mismatch: '
                f'saved {len(cuda_rng)}, available {current_count}')
    arrays=world_arrays(world)
    saved_arrays={k:v for k,v in saved['world'].items() if not is_ephemeral_world_key(k)}
    if arrays.keys()!=saved_arrays.keys():raise ValueError('Checkpoint Warp array layout mismatch')
    for k,v in arrays.items():
        x=saved_arrays[k]
        if tuple(x.shape)!=v.shape or x.numpy().dtype!=np.dtype(wp.dtype_to_numpy(v.dtype)):
            raise ValueError(f'Checkpoint Warp shape/dtype mismatch: {k}')
    for k in MODULES:getattr(model,k).load_state_dict(saved['model']['modules'][k])
    for name,key in (('actor_opt','actors_adam'),('critic_opt','critics_adam')):
        opts=getattr(model,name);states=saved['model'][key]
        if len(opts)!=len(states):raise ValueError('Checkpoint Adam group count mismatch')
        for opt,state in zip(opts,states):opt.load_state_dict(state)
    replay.load_state_dict(saved['replay'])
    for k,v in arrays.items():v.assign(saved_arrays[k].numpy())
    model.updates=int(saved['model']['updates'])
    torch.random.set_rng_state(saved['torch_rng'])
    np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
    if cuda_rng:torch.cuda.set_rng_state_all(cuda_rng)
    return unpack(saved['progress'])
