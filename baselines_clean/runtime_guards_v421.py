"""V421 fail-closed adapter wrapper; frozen V420 physics/ABI remain unchanged."""
from contextlib import contextmanager

import weakref

import torch


@contextmanager
def adapter_stream_scope_v421(adapter):
    if adapter._wp_stream is None:
        yield
        return
    current=torch.cuda.current_stream(adapter.device)
    pointer=int(current.cuda_stream)
    if adapter._warp_scope_depth:
        if pointer!=adapter._cached_torch_stream_ptr:
            raise RuntimeError('Torch CUDA stream changed inside nested Warp scope')
        adapter._warp_scope_depth+=1
        try:yield
        finally:adapter._warp_scope_depth-=1
        return
    previous=getattr(adapter,'_previous_torch_stream_v414',None)
    if pointer!=adapter._cached_torch_stream_ptr:
        if previous is not None:current.wait_stream(previous)
        imported=adapter.wp.stream_from_torch(current)
        # Cache both values only after a successful stream import.
        adapter._wp_stream=imported
        adapter._cached_torch_stream_ptr=pointer
    adapter._warp_scope_depth=1
    try:
        with adapter.wp.ScopedStream(adapter._wp_stream,sync_enter=True,sync_exit=True):yield
    finally:
        adapter._previous_torch_stream_v414=current
        adapter._warp_scope_depth=0


class RuntimeFaultGuardV421:
    def __init__(self,env):
        self.env=weakref.proxy(env)
        self.original_step=weakref.WeakMethod(env._step_impl)
        self.original_reset=weakref.WeakMethod(env.reset)
        env._warp_scope=lambda:adapter_stream_scope_v421(self.env)
        env._step_impl=self.step
        env.reset=self.reset

    def faults(self):
        e=self.env;wp=e.wp;b=e.world.buffers
        return ((wp.to_torch(b['failed'])!=0) | (wp.to_torch(b['geometry_error'])!=0)
                | (wp.to_torch(e.world.network.data['overflow'])!=0))

    @torch.no_grad()
    def reset(self,*args,**kwargs):
        obs=self.original_reset()(*args,**kwargs)
        with self.env._warp_scope():invalid=self.faults().any() | (~torch.isfinite(obs)).any()
        if bool(invalid):raise RuntimeError('Invalid simulator reset; refusing policy/replay input')
        return obs

    @torch.no_grad()
    def step(self,*args,**kwargs):
        output=self.original_step()(*args,**kwargs)
        info=output[-1]
        selected=output[4].bool() if kwargs.get('auto_reset',True) else torch.zeros_like(output[4],dtype=torch.bool)
        failed=selected & self.faults()
        info['reset_failed']=failed
        # The existing locked transition validator checks overflow before replay.
        # Keep that ABI while also exposing the actual reset-failure category.
        info['overflow']=info['overflow'] | failed.to(info['overflow'].dtype)
        return output


def make_env_v421(*,contact_rule='v420',**kwargs):
    from baselines_clean.contact_config_v421 import ContactRuleConfigV421
    cfg=ContactRuleConfigV421(contact_rule=contact_rule)
    from baselines_clean.unified_e2e_evaluation_v414 import _make_env
    env=_make_env(**kwargs)
    if hasattr(env,'world'):env._runtime_fault_guard_v421=RuntimeFaultGuardV421(env)
    if cfg.contact_rule=='v421_closed':
        from baselines_clean.closed_contact_rule_v421 import ClosedContactRuleV421
        env._closed_contact_rule_v421=ClosedContactRuleV421(env.world)
    return env
