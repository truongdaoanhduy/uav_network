"""V399 Neighbor82 RF action atomicity guards shared by the 2RF and 3RF pathways.

All non-strict CUDA checks remain device-side. Does not host-sync, update
statistics or silently substitute an invalid agent action.
"""
from __future__ import annotations
import torch
import warp as wp


def active_worlds_v414(world):
    b=world.buffers
    return (wp.to_torch(b['done'])==0) & (wp.to_torch(b['failed'])==0)


def validate_actor_action_v405(world, xy, dest, strict: bool):
    """Check all non-value ABI fields before any RF/overflow mutation.

    Non-strict CUDA value checks remain tensor-only, with no GPU-host sync.
    The returned mask identifies worlds with invalid XY/destination payloads.
    """
    if (tuple(getattr(xy, 'shape', ())) != (world.envs, 6, 2) or
            tuple(getattr(dest, 'shape', ())) != (world.envs, 6) or
            getattr(xy, 'dtype', None) != wp.float32 or
            getattr(dest, 'dtype', None) != wp.int32):
        raise ValueError("RF action XY/destination Warp ABI mismatch")
    target=world.network.data['data_power_setting'].device
    if xy.device != target or dest.device != target:
        raise ValueError("RF action XY/destination device mismatch")
    xt=wp.to_torch(xy)
    dt=wp.to_torch(dest)
    bad=(~torch.isfinite(xt)).any(dim=(1,2)) | ((dt<0)|(dt>7)).any(dim=1)
    if strict and bool(bad.any()):
        raise ValueError("RF action XY/destination values must be finite/in-range")
    return bad


def validate_two_rf(world,hello,data,strict:bool,invalid_actor=None):
    from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
    for name,power in (("HELLO",hello),("DATA",data)):
        if (not isinstance(power,torch.Tensor) or power.dtype!=torch.float32
                or tuple(power.shape)!=(world.envs,6)):
            raise ValueError(f'{name} RF power requires FP32 (envs,6)')
        enforce_same_device_v395(power,str(world.device),f'{name} RF power')
        if strict and (not bool(torch.isfinite(power).all()) or
                       not bool(((power>=.025-1e-7)&(power<=.1+1e-7)).all())):
            raise ValueError(f'{name} RF power outside [0.025,0.1] W')
    if strict:
        # The RF tolerance is only for acceptance, never for an out-of-range
        # physical setting passed to DataPowerWorldV343 (D1-07).
        return hello.clamp(.025,.1),data.clamp(.025,.1)
    invalid=(((~torch.isfinite(hello)) | (hello<.025-1e-7) |
               (hello>.1+1e-7) | (~torch.isfinite(data)) |
               (data<.025-1e-7) | (data>.1+1e-7)).any(dim=1))
    if invalid_actor is not None:
        invalid = invalid | invalid_actor
    active=active_worlds_v414(world)
    invalid=invalid & active
    wp.to_torch(world.network.data['overflow']).bitwise_or_(invalid.to(torch.uint8))
    out=[]
    for key,power in (('hello_power_setting',hello),('data_power_setting',data)):
        old=wp.to_torch(world.network.data[key])[:,:6]
        clean=torch.nan_to_num(power,nan=.1,posinf=.1,neginf=.025).clamp(.025,.1)
        out.append(torch.where((invalid | ~active)[:,None],old,clean))
    return tuple(out)


def sanitize_three_rf(world,hello,data,ack,invalid_actor=None):
    invalid=torch.zeros((world.envs,),dtype=torch.bool,device=world.device)
    clean=[]
    for power in (hello,data,ack):
        if power is None:
            clean.append(None)
            continue
        invalid |= ((~torch.isfinite(power)) |
                    (power<.025-1e-7) | (power>.1+1e-7)).any(dim=1)
        clean.append(torch.nan_to_num(power,nan=.1,posinf=.1,neginf=.025).clamp(.025,.1))
    if invalid_actor is not None:
        invalid |= invalid_actor
    active=active_worlds_v414(world)
    invalid=invalid & active
    wp.to_torch(world.network.data['overflow']).bitwise_or_(invalid.to(torch.uint8))
    for k,key in enumerate(('hello_power_setting','data_power_setting','ack_power_setting_v392')):
        if clean[k] is not None:
            previous=wp.to_torch(world.network.data[key])[:,:6]
            clean[k]=torch.where((invalid | ~active)[:,None],previous,clean[k])
    return tuple(clean)

def sanitize_legacy_actor_rf_v412(world,hello,data,invalid_actor):
    """Keep DSDV HELLO/DATA settings atomic under strict=False invalid XY/dst."""
    if not isinstance(hello,torch.Tensor) or not isinstance(data,torch.Tensor):
        return hello,data
    if hello.dtype!=torch.float32 or data.dtype!=torch.float32:
        return hello,data
    if hello.shape!=(world.envs,6) or data.shape!=(world.envs,6):
        return hello,data
    from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
    enforce_same_device_v395(hello,world.device,'HELLO RF power')
    enforce_same_device_v395(data,world.device,'DATA RF power')
    active=active_worlds_v414(world)
    invalid=invalid_actor.clone()
    for power in (hello,data):
        invalid |= ((~torch.isfinite(power)) | (power<.025-1e-7) | (power>.5+1e-7)).any(dim=1)
    invalid=invalid & active
    wp.to_torch(world.network.data['overflow']).bitwise_or_(invalid.to(torch.uint8))
    old_hello=wp.to_torch(world.network.data['hello_power_setting'])[:,:6]
    old_data=wp.to_torch(world.network.data['data_power_setting'])[:,:6]
    preserve=(invalid | ~active)[:,None]
    return (torch.where(preserve,old_hello,hello.clamp(.025,.5)),
            torch.where(preserve,old_data,data.clamp(.025,.5)))
