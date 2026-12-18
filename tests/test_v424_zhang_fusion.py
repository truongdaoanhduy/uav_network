"""V424 follows Zhang Eq.16 on counts, for both local and GCS beliefs."""
import copy
import math
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67
from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404
from baselines_clean.runtime_v424 import make_world_v424, close_world_v424


@wp.kernel
def probe(net: NetworkBuffersV67, logm: float, use_max: int,
          out: wp.array2d(dtype=wp.float32)):
    k = wp.tid()
    receiver = int(0) if k == 0 else int(6)
    m = _fuse_uq88_fp32_v404(net, 0, receiver, 70, 1, logm, 0., 1, use_max)
    for i in range(3):
        out[k, i] = m[i]


def test_max_is_over_origin_counts_for_uav_and_gcs():
    env = make_world_v424(num_envs=1, horizon=4, device='cpu', seed=44)
    try:
        world = env.world
        for receiver in (0, 6):
            for origin in (0, 1):
                wp.to_torch(world.network.data['ledger_gen'])[0, receiver, origin, 70] = 1
                wp.to_torch(world.network.data['ledger_pos'])[0, receiver, origin, 70] = 1
                wp.to_torch(world.network.data['ledger_neg'])[0, receiver, origin, 70] = 0
        out = wp.zeros((2, 3), dtype=wp.float32, device='cpu')
        wp.launch(probe, 2, inputs=[world.network.state, float(world.logmf),
            int(world.params.zhang_max_fusion_v364), out], device='cpu')
        expected_f = 1. - math.exp(world.logmf)
        for row in out.numpy():
            assert row[0] == pytest.approx(expected_f, abs=1.e-6)
            assert row[1] == 0.
            assert row[2] == pytest.approx(1. - expected_f, abs=1.e-6)
    finally:
        close_world_v424(env)


def test_scenario_checkpoint_rejects_v423_and_tampered_identity():
    from baselines_clean.runtime_v423 import make_world_v423, close_world_v423
    env = make_world_v424(num_envs=1, horizon=4, device='cpu', seed=44)
    old = make_world_v423(num_envs=1, horizon=4, device='cpu', seed=44)
    try:
        state = env.world.export_state_dict()
        env.world.validate_state_dict(state)
        with pytest.raises(ValueError):
            old.world.validate_state_dict(state)
        with pytest.raises(ValueError, match='V424'):
            env.world.validate_state_dict(old.world.export_state_dict())
        bad = copy.deepcopy(state)
        bad['v424_scenario_contract']['version'] = 'V423'
        with pytest.raises(ValueError, match='V424'):
            env.world.load_state_dict(bad)
        env.world.validate_state_dict(state)
    finally:
        close_world_v424(env)
        close_world_v423(old)
