"""V334 MATD3 identity: exact V333 Actor65, vmax40, amax8 (delta-v<=8/tick).

Algorithm/optimizers unchanged, but different physical dynamics mean a
separate checkpoint provenance identity. Original V333 remains frozen.
"""
from .benchmarl_matd3_peer65_v333 import BenchMARLMATD3Peer65V333


class BenchMARLMATD3Peer65V334(BenchMARLMATD3Peer65V333):
    expected_obs_dim = 65
    checkpoint_format = 'v334_maddpg_td3_ctde_xy2_fixedcomm65_hello90_vmax40_amax8_fp32'
    baseline_mode = 'v334_matd3_continuous_2d_hello90_vmax40_amax8'
