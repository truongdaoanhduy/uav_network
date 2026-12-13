"""V395 production allows exactly MATD3 and MASAC canonical learners."""

import importlib.util

import pytest
import torch

from baselines_clean.unified_e2e_train_eval_2xt4 import ALL_ALGOS, build_agent, build_parser


def test_production_algo_menu_has_only_two_canonical_learners():
    assert ALL_ALGOS == ("matd3", "masac")
    assert tuple(build_parser()._option_string_actions["--algo"].choices) == ALL_ALGOS


@pytest.mark.parametrize("name,module", [
    ("fast_matd3_simbav2", "fast_matd3_simbav2_fp32"),
    ("flash_masac_dist", "flash_masac_dist_fp32"),
])
def test_removed_learners_not_importable_or_runnable(name, module):
    assert importlib.util.find_spec("baselines_clean." + module) is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--algo", name])
    with pytest.raises(ValueError, match="Unsupported --algo"):
        build_agent(name, True, 6, 91, 5, 8, torch.device("cpu"), 44, num_envs=1)


def test_canonical_algorithms_are_still_importable():
    from baselines_clean import CanonicalMATD3FP32, CanonicalMASACFP32
    assert CanonicalMATD3FP32 is not None
    assert CanonicalMASACFP32 is not None
