"""V331 separate MATD3 scientific identity: source 90B HELLO, Zhang 60D actor.

Algorithm/optimizers remain V295 Ackermann MATD3. Only the declared actor
and centralized critic observation dimensions change (95/570 -> 60/360).
Old V295 remains pinned at 95/570 and retains its checkpoint format.
"""
from .benchmarl_matd3_reference import BenchMARLMATD3Reference


class BenchMARLMATD3Hello90V331(BenchMARLMATD3Reference):
    expected_obs_dim = 60
    checkpoint_format = 'v331_paper_maddpg_td3_ctde_xy2_fixedcomm60_hello90_fp32'
    baseline_mode = 'v331_matd3_continuous_2d_hello90'
