"""V339 MATD3 2D navigation policy consuming HELLO-decoded peer observation.

Same twin Q and TD3 loss as V295 reference, distinct input schema and
checkpoint identity. P_HELLO is fixed in this isolated navigation ablation.
"""
from .benchmarl_matd3_reference import BenchMARLMATD3Reference


class BenchMARLMATD3Network85V339(BenchMARLMATD3Reference):
    expected_obs_dim=85
    checkpoint_format='v339_matd3_ctde_xy2_hello110_decoded_peer85_fp32'
    baseline_mode='v339_navigation_matd3_xy2_decoded_peer85_hello110'
