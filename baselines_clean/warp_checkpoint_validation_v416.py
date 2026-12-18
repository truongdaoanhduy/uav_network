"""Validate adapter priors and complete owned world state without copying live data."""
import numpy as np
import torch


def validate_warp_adapter_state_v416(env,state):
    if not isinstance(state,dict) or state.get('schema')!='V395_WARP_ADAPTER_STATE':
        raise ValueError('Warp adapter checkpoint schema mismatch')
    n_envs=state.get('num_envs'); ack_p=state.get('learned_ack_power_v392',False)
    if type(n_envs) is not int or n_envs!=env.num_envs:
        raise ValueError('Warp adapter checkpoint num_envs mismatch')
    if type(ack_p) is not bool or ack_p!=env.learned_ack_power_v392:
        raise ValueError('WarpOneHopZeroSyncAdapter learned_ack_power_v392 mismatch.')
    if state.get('obs_schema_v404','v395_91d')!=env.obs_schema_v404:
        raise ValueError('Warp adapter 91D/92D schema cannot be cross-loaded')
    if state.get('reward_mode')!=env.reward_mode:
        raise ValueError('Warp adapter checkpoint reward_mode mismatch')
    expected=getattr(env.world,'effective_contract_report_v405',{}).get('v405_executed_overrides')
    if state.get('effective_runtime_overrides_v405')!=expected:
        saved=state.get('effective_runtime_overrides_v405')
        differences=(sorted(k for k in set(saved)|set(expected)
            if saved.get(k)!=expected.get(k))
            if isinstance(saved,dict) and isinstance(expected,dict)
            else ['missing runtime contract'])
        raise ValueError('Warp adapter active Neighbor82 scientific runtime contract mismatch at '
            + ', '.join(differences))
    for key,dst in [('prior_hello',env.prior_hello),('prior_data',env.prior_data),
                    ('prior_ack',env.prior_ack),('prev_retry',env._prev_retry)]:
        src=state.get(key)
        if dst is None:
            if src is not None:raise ValueError(f'Warp adapter checkpoint {key} unexpected')
        elif (not isinstance(src,torch.Tensor) or src.shape!=dst.shape or src.dtype!=dst.dtype
                or (src.is_floating_point() and not bool(torch.isfinite(src).all()))):
            raise ValueError(f'Warp adapter checkpoint {key} dtype/shape/finite mismatch')
    ws=state.get('world_state')
    if not isinstance(ws,dict) or ws.get('mode') not in ('export_state_dict','world_arrays'):
        raise ValueError('Warp adapter checkpoint world_state mode mismatch')
    if ws['mode']=='export_state_dict':
        if not hasattr(env.world,'validate_state_dict'):
            raise ValueError('Warp world has no read-only checkpoint validator')
        env.world.validate_state_dict(ws.get('data'))
        return
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays,is_ephemeral_world_key
    dsts=world_arrays(env.world)
    if not isinstance(ws.get('data'),dict):raise ValueError('Warp checkpoint arrays missing')
    srcs={k:v for k,v in ws['data'].items() if not is_ephemeral_world_key(k)}
    if set(srcs)!=set(dsts):raise ValueError('Warp checkpoint array names mismatch')
    for key,dst in dsts.items():
        src=srcs[key]
        if (not isinstance(src,torch.Tensor) or tuple(src.shape)!=tuple(dst.shape)
                or src.detach().cpu().numpy().dtype!=np.dtype(env.wp.dtype_to_numpy(dst.dtype))
                or (src.is_floating_point() and not bool(torch.isfinite(src).all()))):
            raise ValueError(f'Warp checkpoint array {key} dtype/shape/finite mismatch')
