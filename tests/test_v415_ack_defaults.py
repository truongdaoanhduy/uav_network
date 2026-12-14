"""Direct construction must preserve the canonical three learned RF heads."""
import inspect
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, OneHopWorldV365


@pytest.fixture(scope='module')
def params():
    return make_one_hop_world_v365(envs=1, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82).params


def test_direct_neighbor82_default_learns_ack_and_roundtrips(params):
    world = OneHopWorldV365(params)
    assert world._learned_ack_power_v392 is True
    assert world.network.dims.ack_power_control_v392 == 1
    power = torch.full((1, 6), .075, dtype=torch.float32)
    world.set_ack_power_v392(power)
    restored = OneHopWorldV365(params)
    restored.load_state_dict(world.export_state_dict())
    torch.testing.assert_close(
        wp.to_torch(restored.network.data['ack_power_setting_v392'])[:, :6],
        power, atol=0, rtol=0)


def test_explicit_fixed_ack_ablation_stays_available(params):
    world = OneHopWorldV365(params, learned_ack_power_v392=False)
    assert world._learned_ack_power_v392 is False
    assert world.network.dims.ack_power_control_v392 == 0


@pytest.mark.parametrize('bad', [0, 1, 'false', 'true'])
def test_direct_constructor_rejects_nonboolean_ack_mode(params, bad):
    with pytest.raises(ValueError, match='learned_ack_power_v392'):
        OneHopWorldV365(params, learned_ack_power_v392=bad)


def test_legacy_cpu_adapter_defaults_to_all_three_learned_rf_heads():
    from uav_baselines.world_adapter import CPUWorldAdapter
    # This public CPU entrypoint constructs Neighbor82 unconditionally.
    assert inspect.signature(CPUWorldAdapter).parameters[
        'learned_ack_power_v392'].default is True
