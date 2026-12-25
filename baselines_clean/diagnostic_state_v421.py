"""Read-only preflight for resumable telemetry, separate from learner math."""
import torch


def validate_diagnostic_state(state,*,num_envs,keys,warp):
    from baselines_clean.rollout_diagnostics_v420 import NET_COUNTERS
    if (not isinstance(state,dict) or state.get('schema')!='V421_TRAIN_DIAGNOSTIC_STATE_1'
            or type(state.get('start_step')) is not int or state['start_step']<0):
        raise ValueError('Invalid training diagnostic checkpoint schema/progress')
    for field in ('sums','weights'):
        values=state.get(field)
        if not isinstance(values,dict) or set(values)!=set(keys):
            raise ValueError('Training diagnostic checkpoint fields changed')
        for value in values.values():
            if (not isinstance(value,torch.Tensor) or value.shape!=() or value.dtype not in (torch.float32,torch.float64)
                    or not bool(torch.isfinite(value)) or (field=='weights' and bool(value<0))):
                raise ValueError('Invalid training diagnostic checkpoint tensor')
    previous=state.get('previous')
    if not isinstance(previous,dict) or (previous and (not warp or set(previous)!=set(NET_COUNTERS))):
        raise ValueError('Invalid diagnostic network counter inventory')
    for value in previous.values():
        if not isinstance(value,torch.Tensor) or value.shape!=(num_envs,) or value.dtype!=torch.int64:
            raise ValueError('Invalid diagnostic network counter checkpoint')


def validate_window_state(state):
    if not isinstance(state,dict) or state.get('schema')!='V421_TRAIN_WINDOW_STATE_1':
        raise ValueError('Invalid training window checkpoint schema')
    for key,dtype in (('reward',torch.float32),('invalid',torch.bool)):
        value=state.get(key)
        if not isinstance(value,torch.Tensor) or value.shape!=() or value.dtype!=dtype:
            raise ValueError('Invalid training window checkpoint tensor')
    for key in ('steps','updates'):
        if type(state.get(key)) is not int or state[key]<0:raise ValueError('Invalid training window count')
    elapsed=state.get('elapsed_s')
    import math
    if isinstance(elapsed,bool) or not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<0:
        raise ValueError('Invalid training window elapsed time')
