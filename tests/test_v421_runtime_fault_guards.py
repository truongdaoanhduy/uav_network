"""Reset errors must reach the existing fail-closed replay validation."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_failed_auto_reset_cannot_pass_as_valid_transition(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires Vast CUDA')
    from baselines_clean.runtime_guards_v421 import make_env_v421
    from baselines_clean.transition_validation_v415 import validate_training_transition
    env=make_env_v421(use_warp=True,num_envs=2,obs_dim=91,cont_dim=5,disc_dim=8,
        horizon=1,device=torch.device(device),seed=44,reward_mode='auto',strict_host_checks=False)
    obs=env.reset(seed=44);original=env.world.auto_reset_gpu
    def reset_fault():
        original()
        env.wp.to_torch(env.world.buffers['failed'])[0]=1
        env.wp.to_torch(env.world.buffers['geometry_error'])[0]=2
        env.wp.to_torch(env.world.buffers['obs'])[0].zero_()
    env.world.auto_reset_gpu=reset_fault
    action=torch.zeros(2,6,5,device=device)
    nxt,reward,term,trunc,done,info=env.step(action,torch.zeros(2,6,dtype=torch.uint8,device=device))
    assert info['reset_failed'].tolist()==[True,False]
    assert info['overflow'].tolist()==[1,0]
    with pytest.raises(RuntimeError,match='Invalid training transition'):
        validate_training_transition(obs,action,nxt,reward,info)


def test_stream_import_failure_does_not_commit_cache_pointer(monkeypatch):
    from baselines_clean.runtime_guards_v421 import adapter_stream_scope_v421
    stream=SimpleNamespace(cuda_stream=22)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda device:stream)
    def failed_import(current):raise RuntimeError('injected import failure')
    old=object()
    adapter=SimpleNamespace(device='cuda:0',wp=SimpleNamespace(stream_from_torch=failed_import),
        _wp_stream=old,_cached_torch_stream_ptr=11,_warp_scope_depth=0)
    with pytest.raises(RuntimeError,match='import failure'):
        with adapter_stream_scope_v421(adapter):pass
    assert adapter._cached_torch_stream_ptr==11 and adapter._wp_stream is old
    assert adapter._warp_scope_depth==0


def test_guard_does_not_retain_an_unused_environment_until_gc():
    import weakref
    from baselines_clean.runtime_guards_v421 import RuntimeFaultGuardV421
    class Adapter:
        def reset(self):pass
        def _step_impl(self):pass
    env=Adapter();reference=weakref.ref(env)
    env._runtime_fault_guard_v421=RuntimeFaultGuardV421(env)
    del env
    assert reference() is None,'Guard keeps its CUDA environment alive through a reference cycle'
