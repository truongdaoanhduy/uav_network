"""The mixed bridge must preserve real World data, resets and metric identity."""
import os
import torch
import warp as wp
from baselines_clean import unified_e2e_train_eval_2xt4 as runner
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter
from audit.v396_matd3_followup.mixed_world_adapter import BridgedWarpCPUEnv


def test_real_world_bridge_preserves_terminal_next_obs_and_all_metrics():
    cache = os.environ.get("V396_WARP_NO_AVX_CACHE")
    if cache:
        from audit.v396_matd3_followup.experimental_cpu_target_guard import install_cpu_target_guard
        wp.config.kernel_cache_dir = cache
        install_cpu_target_guard()
    learner_device = torch.device(os.environ.get("V396_TEST_DEVICE", "cpu"))
    runner.configure_strict_fp32()
    torch.manual_seed(44)
    kwargs = dict(num_envs=2, seed=44, horizon=4)
    reference = runner.WarpOneHopZeroSyncAdapter(device="cpu", **kwargs)
    bridge = BridgedWarpCPUEnv(learner_device=learner_device, **kwargs)
    assert isinstance(bridge, runner.WarpOneHopZeroSyncAdapter)
    assert bridge.world.params.device == "cpu"
    obs = reference.reset(seed=44)
    assert torch.equal(obs, bridge.reset(seed=44).cpu())
    adapter = Neighbor82ActionAdapter(cont_dim=4, disc_dim=8,
                                      power_cap_w=.1, p_max_w=.1)
    saw_terminal = False
    saw_distinct_reset_obs = False
    for _ in range(8):
        cont, disc = runner.sample_uniform_warmup_actions(obs, adapter, 8)
        expected = reference.step(cont, disc, auto_reset=True)
        actual = bridge.step(cont.to(learner_device), disc.to(learner_device), auto_reset=True)
        for left, right in zip(expected[:5], actual[:5]):
            assert right.device == learner_device
            assert torch.equal(left, right.cpu())
        assert expected[5].keys() == actual[5].keys()
        for key in expected[5]:
            assert torch.equal(expected[5][key], actual[5][key].cpu()), key
        if expected[4].bool().any():
            saw_terminal = True
            saw_distinct_reset_obs |= not torch.equal(expected[0], expected[5]["reset_obs"])
        obs = expected[5]["reset_obs"]
    assert saw_terminal and saw_distinct_reset_obs
