"""Preflight V423 learner payloads on an isolated copy before updating live state."""
import copy
from dataclasses import asdict
import torch


def _model_state(model,payload,load_optimizers):
    saved=payload.get("model_state_dict")
    expected=model.state_dict()
    if not isinstance(saved,dict) or saved.keys()!=expected.keys():
        raise ValueError("V423 checkpoint model state keys mismatch")
    state=dict(saved)
    if not load_optimizers:
        state.update({key:value for key,value in expected.items()
                      if key.startswith(("alpha_c_opt.","alpha_d_opt."))})
    for key,value in state.items():
        reference=expected[key]
        if (not isinstance(value,torch.Tensor) or value.shape!=reference.shape
                or value.dtype!=reference.dtype):
            raise ValueError("V423 checkpoint tensor shape/dtype mismatch: "+key)
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError("V423 checkpoint contains nonfinite tensor: "+key)
        if key.endswith('._radial_xy_v424'):
            radial=getattr(model.cfg,'xy_mapping_v424',None)=='radial_tanh'
            if value.dtype!=torch.bool or bool((value!=radial).any()):
                raise ValueError('V424 checkpoint action mapping differs from declared config')
        if key.endswith(("running_var","num_batches_tracked",".v",".step_count")):
            if bool((value<0).any()):
                raise ValueError("V423 checkpoint negative variance/counter: "+key)
        if key.endswith(".step_count") and bool((value!=value.trunc()).any()):
            raise ValueError("V423 checkpoint fractional alpha counter")
    return state


def _optimizer(optimizer,saved):
    if not isinstance(saved,dict) or not isinstance(saved.get("state"),dict):
        raise ValueError("V423 checkpoint optimizer state missing")
    groups=saved.get("param_groups")
    if not isinstance(groups,list) or len(groups)!=len(optimizer.param_groups):
        raise ValueError("V423 checkpoint optimizer parameter groups mismatch")
    indices=[]
    for group,reference in zip(groups,optimizer.param_groups):
        if not isinstance(group,dict):raise ValueError("Invalid optimizer group")
        indices.extend(group.get("params",[]))
        for key in ("lr","betas","eps"):
            actual=tuple(group.get(key,())) if key=="betas" else group.get(key)
            expected=tuple(reference[key]) if key=="betas" else reference[key]
            if actual!=expected:raise ValueError("V423 checkpoint optimizer contract mismatch: "+key)
    if len(indices)!=len(set(indices)) or set(indices)!=set(saved["state"]):
        raise ValueError("V423 checkpoint optimizer parameter inventory mismatch")
    for state in saved["state"].values():
        for key in ("exp_avg","exp_avg_sq"):
            value=state.get(key)
            if (not isinstance(value,torch.Tensor) or value.dtype!=torch.float32
                    or not bool(torch.isfinite(value).all())):
                raise ValueError("V423 checkpoint invalid optimizer moment: "+key)
            if key=="exp_avg_sq" and bool((value<0).any()):
                raise ValueError("V423 checkpoint negative optimizer second moment")
    # The optimizer also validates clock integrality, parameter shapes and device clocks.
    optimizer.load_state_dict(saved)


def _apply(model,payload,load_optimizers):
    model.load_state_dict(_model_state(model,payload,load_optimizers))
    dirty=getattr(model,"_critic_polyak_dirty",None)
    if isinstance(dirty,torch.Tensor):dirty.zero_()
    if load_optimizers:
        _optimizer(model.actor_opt,payload.get("actor_opt"))
        _optimizer(model.critic_opt,payload.get("critic_opt"))
        model.update_steps=payload["update_steps"]


def validate_payload_v423(model,payload,*,load_optimizers=True):
    if not isinstance(payload,dict) or payload.get("config")!=asdict(model.cfg):
        raise ValueError("V423 checkpoint architecture/config mismatch")
    counter=payload.get("update_steps")
    if type(counter) is not int or counter<0:
        raise ValueError("V423 checkpoint update counter invalid")
    # Never clone a live CUDA learner on the GPU merely to validate a file.
    # CPU construction preserves global CPU RNG and never initializes CUDA RNG.
    if model.device.type=="cuda":
        rng=torch.get_rng_state()
        try:
            shadow=type(model)(config=copy.deepcopy(model.cfg),device="cpu")
        finally:
            torch.set_rng_state(rng)
    else:
        shadow=copy.deepcopy(model)
    # torch.optim's pickle/deepcopy state omits custom optimizer attributes.
    # Restore the mask-axis contract on the isolated copies before preflight.
    for name in ("actor_opt","critic_opt"):
        getattr(shadow,name).num_agents=getattr(model,name).num_agents
    try:
        _apply(shadow,payload,load_optimizers)
    except (RuntimeError,TypeError,KeyError,AttributeError,ValueError) as error:
        raise ValueError("Invalid V423 learner checkpoint: "+str(error)) from error


def load_checkpoint_v423(model,path,*,load_optimizers=True):
    payload=torch.load(path,map_location="cpu",weights_only=False)
    validate_payload_v423(model,payload,load_optimizers=load_optimizers)
    _apply(model,payload,load_optimizers)
    return payload
