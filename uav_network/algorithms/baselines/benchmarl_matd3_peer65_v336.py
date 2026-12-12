"""V336: MATD3 Actor65 unchanged; altitude100m and automatic ground/peer FoVs.

The new checkpoint identity distinguishes the sensing/PHY/geometry changes.
"""
from .benchmarl_matd3_peer65_v333 import BenchMARLMATD3Peer65V333


class BenchMARLMATD3Peer65V336(BenchMARLMATD3Peer65V333):
    expected_obs_dim = 65
    checkpoint_format = 'v336_maddpg_td3_ctde_xy2_fixedcomm65_hello90_vmax40_amax8_alt100_autofov_fp32'
    baseline_mode = 'v336_matd3_continuous_2d_hello90_vmax40_amax8_alt100_autofov'
