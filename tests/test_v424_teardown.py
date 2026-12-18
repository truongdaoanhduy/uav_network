"""Exercise the CUDA hook order on CPU, plus real CUDA where available."""
import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_close_unwinds_narrow_injection_and_contact_idempotently(device):
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires Vast CUDA")
    from baselines_clean.runtime_v423 import make_world_v423, close_world_v423
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    env = make_world_v423(num_envs=1, horizon=4, device=device, seed=44)
    contact = env._closed_contact_rule_v421
    if device == "cpu":
        env.world._launch = NarrowInjectLaunchV421(env.world._launch)
    narrow = env.world._launch
    assert isinstance(narrow, NarrowInjectLaunchV421)
    # This is the real wrapper installed by CUDA production, not a stub.
    close_world_v423(env)
    assert contact.closed
    assert "v421_contact_mode" not in env.world.buffers
    assert "v422_no_route_mode" not in env.world.buffers
    assert not isinstance(env.world._launch, NarrowInjectLaunchV421)
    assert not narrow.cache
    close_world_v423(env)


def test_close_restores_instrumentation_before_unwinding_narrow_hook():
    from baselines_clean.runtime_v423 import make_world_v423, close_world_v423
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    env = make_world_v423(num_envs=1, horizon=4, device="cpu", seed=44)
    original = NarrowInjectLaunchV421(env.world._launch)
    env.world._launch = lambda *args: original(*args)
    close_world_v423(env, original_launch=original)
    assert env._closed_contact_rule_v421.closed
