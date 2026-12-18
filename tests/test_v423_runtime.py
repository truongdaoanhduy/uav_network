"""V423 must activate the fixed MAC, not just record a config label."""
import pytest
import torch


def test_selected_world_really_installs_fixed_network():
    from baselines_clean.runtime_v423 import make_world_v423, close_world_v423
    env=make_world_v423(num_envs=1,horizon=4,device="cpu",seed=44)
    try:
        assert env.world._no_route_world_v422.contract["no_route_is_busy"] is False
        assert "v422_no_route_mode" in env.world.buffers
    finally:
        close_world_v423(env)


def test_cpu_comparison_refuses_nonzero_penalty_or_missing_variants(tmp_path):
    from scripts.experiments.v423_cpu_compare import CPUConfig
    with pytest.raises(ValueError):
        CPUConfig(pre_tanh_reg=.001)
    with pytest.raises(ValueError):
        CPUConfig(outer_steps=0)
