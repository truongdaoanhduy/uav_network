"""Compare the actual CPU/Warp and NumPy watermark feature with legal slots."""
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.environment.core import ZhangXue7NodePacketEnv


@pytest.mark.parametrize('mule', [False, True])
@pytest.mark.parametrize('others,expected', [(0, 0.), (3, .5), (6, 1.)])
def test_watermarks_exclude_self_in_both_reference_paths(mule, others, expected):
    world = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    world.network.dims.enable_data_mule = int(mule)
    ack = wp.to_torch(world.network.data['ack_origin_gen'])
    ack[0, 0, :, :] = -1
    ack[0, 0, :others + 1, :] = 1  # include an intentionally invalid self watermark
    if others == 6:
        ack[0, 0, 0, :] = -1
    world._observe()
    env = ZhangXue7NodePacketEnv(EnvConfigV54(enable_peer_dissemination=True,
        enable_data_mule_forwarding=mule), seed=44)
    env.reset(seed=44)
    if mule:
        env.net.ack_wm_origin_ts[0] = -1
        env.net.ack_wm_origin_ts[0, :others + 1] = 1
        if others == 6:
            env.net.ack_wm_origin_ts[0, 0] = -1
    else:
        env.net.ack_wm_pos[0] = 0
        env.net.ack_wm_neg[0] = 0
        env.net.ack_wm_pos[0, :others + 1] = 1
        if others == 6:
            env.net.ack_wm_pos[0, 0] = 0
    obs, *_ = env._build_obs_state_mask()
    assert (float(world.buffers['obs'].numpy()[0, 0, 12]), float(obs[0, 12])) == pytest.approx((expected, expected))
