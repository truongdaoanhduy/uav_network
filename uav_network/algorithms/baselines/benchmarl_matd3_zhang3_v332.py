"""V332 separate MATD3 scientific identity: source 90B HELLO, Zhang 50D actor.

Algorithm/optimizers remain V295 MATD3. Relative to V331, only the
obstacle-observation schema and consequent Actor/Critic dims change:
60/360 -> 50/300. Old V331 stays pinned to 60/360 and retains its identity.
"""
from .benchmarl_matd3_reference import BenchMARLMATD3Reference


class BenchMARLMATD3Zhang3V332(BenchMARLMATD3Reference):
    expected_obs_dim = 50
    checkpoint_format = 'v332_paper_maddpg_td3_ctde_xy2_fixedcomm50_hello90_fp32'
    baseline_mode = 'v332_matd3_continuous_2d_hello90'
