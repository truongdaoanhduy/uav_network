"""Run the same RED/GREEN corner cases on real CUDA arrays and kernels.

The fixture changes only array/launch placement in test helpers; production
Warp functions and assertions are identical to their CPU counterparts.
"""
import pytest
import torch
import warp as wp
from tests import test_v399_blackout_expiry as expiry
from tests import test_v399_blackout_ack_wait as ack
from tests import test_v399_energy_retirement as energy
from tests import test_v399_blocked_violations as blocked
from tests import test_v399_padding_energy as padding
from tests import test_v399_dead_obstacle as obstacle
from tests import test_v399_phy_isolation as phy
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and wp.is_cuda_available()),
                               reason='Real NVIDIA CUDA hardware required')


class CudaPlacement:
    def __getattr__(self, name):
        target = getattr(wp, name)
        if name not in ('launch', 'zeros', 'array', 'empty', 'ones', 'full'):
            return target
        def call(*args, **kwargs):
            kwargs['device'] = 'cuda:0'
            return target(*args, **kwargs)
        return call


def place_world(monkeypatch, module):
    original = module.make_one_hop_world_v365
    def create(*args, **kwargs):
        kwargs['device'] = 'cuda:0'
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'make_one_hop_world_v365', create)
    if hasattr(module, 'wp'):
        monkeypatch.setattr(module, 'wp', CudaPlacement())


@pytest.mark.parametrize('offset', [-1, 0, 100])
@pytest.mark.parametrize('kind', [expiry.PKT_DATA, expiry.PKT_E2E_ACK])
def test_cuda_queue_expiry(monkeypatch, offset, kind):
    original = expiry.network
    monkeypatch.setattr(expiry, 'network', lambda: original('cuda:0'))
    expiry.test_blackout_extends_live_data_and_application_ack_queue_entries(offset, kind)


@pytest.mark.parametrize('offset', [-1, 0, 100])
def test_cuda_pending_expiry(monkeypatch, offset):
    original = expiry.network
    monkeypatch.setattr(expiry, 'network', lambda: original('cuda:0'))
    expiry.test_blackout_does_not_resurrect_expired_pending_watermarks(offset)


@pytest.mark.parametrize('decoupled', [False, True])
def test_cuda_interrupted_ack_wait(monkeypatch, decoupled):
    monkeypatch.setattr(ack, 'network', lambda: expiry.network('cuda:0'))
    ack.test_blackout_releases_ack_wait_without_losing_data_or_retry_history(decoupled)


@pytest.mark.parametrize('compatibility', [False, True])
def test_cuda_muted_compensation(monkeypatch, compatibility):
    place_world(monkeypatch, energy)
    energy.test_muted_funded_radio_preserves_compensation_until_retirement(compatibility)


def test_cuda_retirement_ledger(monkeypatch):
    place_world(monkeypatch, energy)
    energy.test_retirement_ledger_keeps_compensation_delta_when_post_balance_is_zero()


def test_cuda_blocked_violation_clear(monkeypatch):
    place_world(monkeypatch, blocked)
    blocked.test_blocked_step_clears_stale_geometry_counts_without_changing_reward()


@pytest.mark.parametrize('accel', [False, True])
@pytest.mark.parametrize('start,speed', [(1200.0, 0.0), (1190.0, 10.0), (500.0, 40.0)])
def test_cuda_padding_energy(monkeypatch, accel, start, speed):
    place_world(monkeypatch, padding)
    padding.test_padding_energy_uses_accepted_speed(accel, start, speed)


def test_cuda_dead_obstacle(monkeypatch):
    place_world(monkeypatch, obstacle)
    obstacle.test_dead_neighbor82_uav_has_only_missing_obstacle_sentinels()


def test_cuda_failed_rf_positions(monkeypatch):
    place_world(monkeypatch, phy)
    phy.test_update_phy_preserves_rf_position_scratch_for_blocked_sibling()


def test_cuda_checkpoint_restores_next_transition_including_unsigned_buffers():
    def create():
        return WarpOneHopZeroSyncAdapter(1, device='cuda:0', seed=44, horizon=8,
            learned_ack_power_v392=True, strict_host_checks=False)
    original = create()
    action = torch.zeros((1, 6, 5), device='cuda:0')
    dest = torch.full((1, 6), 7, device='cuda:0', dtype=torch.uint8)
    for _ in range(3):
        original.step(action, dest, auto_reset=False)
    state = original.state_dict()
    expected = original.step(action, dest, auto_reset=False)
    restored = create()
    restored.load_state_dict(state)
    actual = restored.step(action, dest, auto_reset=False)
    for left, right in zip(expected[:5], actual[:5]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for key in ('energy_j', 'gcs_offered', 'gcs_received', 'out_of_bounds', 'collision'):
        torch.testing.assert_close(expected[-1][key], actual[-1][key], rtol=0, atol=0)
