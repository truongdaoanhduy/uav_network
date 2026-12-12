"""Executed radio-action units and peer telemetry masking."""
import torch
P_MIN=.025
P_MAX=.5
POWER_REF=.1

def normalized_power_w_v365(x:torch.Tensor,*,strict:bool=True)->torch.Tensor:
    # D5-02: CUDA can validate at a batch boundary instead of forcing two
    # GPU->CPU scalar synchronizations for every action on every step.
    if strict and (not bool(torch.isfinite(x).all()) or bool(((x< -1.000001)|(x>1.000001)).any())):
        raise ValueError('Power action must be finite normalized [-1,1]')
    return (P_MIN+(P_MAX-P_MIN)*(x+1.)/2.).contiguous()


def resolve_torch_device_v395(name:str,label:str='device')->torch.device:
    if not isinstance(name,str) or not (name=='cpu' or name=='cuda' or
        (name.startswith('cuda:') and name[5:].isdigit())):
        raise ValueError(f'{label} must be cpu, cuda or cuda:<index>, got {name!r}')
    dev=torch.device(name)
    if dev.type=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(f'{label}={name} requested but no CUDA GPU is available')
        i=torch.cuda.current_device() if dev.index is None else dev.index
        if i>=torch.cuda.device_count():
            raise RuntimeError(f'{label}={name} out of range for {torch.cuda.device_count()} GPU(s)')
        return torch.device(f'cuda:{i}')
    return dev


def enforce_same_device_v395(x:torch.Tensor, world_device:str, label:str):
    expected=torch.device(world_device)
    if expected.type=='cuda' and expected.index is None:
        expected=torch.device(f'cuda:{torch.cuda.current_device()}')
    if x.device!=expected:
        raise ValueError(f'{label} device {x.device} must match world {expected}')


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


