"""Read-only validation of owned Warp checkpoint buffers before upload."""
from dataclasses import asdict
import torch
from zhang_xue.gpu.state_v67 import wp


def validate_one_hop_state_v416(world,state):
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays, source_digest, is_ephemeral_world_key
    if not isinstance(state, dict) or state.get('schema') != 'V395_ONEHOP_WORLD_STATE':
        raise ValueError('OneHopWorldV365 state schema mismatch')
    if int(state.get('envs', -1)) != int(world.envs):
        raise ValueError(f"OneHopWorldV365 envs mismatch: {state.get('envs')} != {world.envs}")
    if bool(state.get('learned_ack_power_v392', False)) != bool(world._learned_ack_power_v392):
        raise ValueError('OneHopWorldV365 learned_ack_power_v392 mismatch')
    if int(state.get('horizon', -1)) != int(world.params.horizon):
        raise ValueError('OneHopWorldV365 checkpoint horizon mismatch')
    if int(state.get('seed', -1)) != int(world.params.seed):
        raise ValueError('OneHopWorldV365 checkpoint seed mismatch')
    if state.get('world_params') != asdict(world.params):
        raise ValueError('OneHopWorldV365 full physical/scenario parameter mismatch')
    if state.get('network_routing_profile') != str(world.network.routing_profile):
        raise ValueError('OneHopWorldV365 network routing profile mismatch')
    if state.get('source_digest') != source_digest():
        raise ValueError('OneHopWorldV365 runtime source digest mismatch')
    saved_arrays = state.get('arrays')
    if isinstance(saved_arrays, dict):
        saved_arrays = {k:v for k,v in saved_arrays.items() if not is_ephemeral_world_key(k)}
    if not isinstance(saved_arrays, dict):
        raise ValueError('OneHopWorldV365 state missing arrays dict')
    local_arrays = world_arrays(world)
    if set(saved_arrays.keys()) != set(local_arrays.keys()):
        raise ValueError('OneHopWorldV365 Warp array layout mismatch')
    for k, dst in local_arrays.items():
        src = saved_arrays[k]
        if not isinstance(src, torch.Tensor):
            raise ValueError(f'OneHopWorldV365 array {k} is not a torch.Tensor')
        # Warp array dtype is metadata: NEVER D2H copy the old GPU
        # buffer just to ask about its dtype. Validate ALL first.
        target_np_dtype = wp.dtype_to_numpy(dst.dtype)
        src_np = src.detach().cpu().numpy()
        if tuple(src_np.shape) != tuple(dst.shape) or src_np.dtype != target_np_dtype:
            raise ValueError(
                f'OneHopWorldV365 array {k} shape/dtype mismatch: '
                f'{src_np.shape}/{src_np.dtype} vs {dst.shape}/{target_np_dtype}'
            )
    return saved_arrays,local_arrays
