"""V410-D5-02: generic canonical 3RF learner defaults must not silently exceed Neighbor82."""
from baselines_clean.matd3_benchmarl_fp32 import MATD3Config
from baselines_clean.masac_benchmarl_fp32 import MASACConfig


def test_new_learner_defaults_align_neighbor82_one_tenth_watt():
    for cls in (MATD3Config,MASACConfig):
        c=cls()
        assert c.p_min_w==0.025
        assert c.p_max_w==0.1
        assert c.power_cap_w==0.1


def test_half_watt_ablation_stays_explicitly_possible():
    for cls in (MATD3Config,MASACConfig):
        c=cls(p_max_w=0.5,power_cap_w=0.5)
        assert c.p_max_w==0.5 and c.power_cap_w==0.5
