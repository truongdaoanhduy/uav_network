"""V333 separate MATD3 scientific identity: source 90B HELLO, Zhang 65D actor.

Algorithm and optimizers remain V295 MATD3. Relative to V332: 50/300 ->
65/390 Actor/Critic input and an independent physical change from vmax=50,
amax=10 to vmax=40, amax=5. Both differences must be controlled in ablation.
Old V331/V332 branches retain their original checkpoint and config identity.
"""
from .benchmarl_matd3_reference import BenchMARLMATD3Reference


class BenchMARLMATD3Peer65V333(BenchMARLMATD3Reference):
    expected_obs_dim = 65
    checkpoint_format = 'v333_paper_maddpg_td3_ctde_xy2_fixedcomm65_hello90_fp32'
    baseline_mode = 'v333_matd3_continuous_2d_hello90'
