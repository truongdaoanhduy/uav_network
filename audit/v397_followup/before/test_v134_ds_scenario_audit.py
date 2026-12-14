"""V134 scenario DS-only negative gates and paper-calibration exposure.

No canonical algorithm or V133 active scenario YAML is modified.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"research/zhang_xue/configs"
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.belief.dempster_shafer import (
    counts_to_canonical_ds_stable,fuse_raw_provenance_counts,
    sensor_likelihood_to_bba,
)
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params



def test_retired_bayesian_Warp_kernel_fail_closed_instead_of_being_imported():
    with pytest.raises(ImportError,match="retired"):
        importlib.import_module("zhang_xue.gpu.kernels.mission_v91_bayesian")

def test_DS_vacuous_and_first_passage_numeric_from_actual_equation():
    assert fuse_raw_provenance_counts([0]*6,[0]*6,[-1]*6)==(0.0,0.0,1.0)
    first=counts_to_canonical_ds_stable(1,0,0.8,0.8)
    second=counts_to_canonical_ds_stable(2,0,0.8,0.8)
    assert first[0]==pytest.approx(.8)
    assert first[2]==pytest.approx(.2)
    assert second[0]==pytest.approx(.96)
    assert second[2]==pytest.approx(.04)
    assert first[0]<.90 and second[0]>=.90 and second[2]<.20


def test_temporally_correlated_false_positive_risk_is_a_science_gate_not_a_code_fix():
    pf=.03
    independent_two_fp=pf*pf
    fully_dependent_two_fp=pf
    assert fully_dependent_two_fp/independent_two_fp==pytest.approx(1/pf)
    assert fully_dependent_two_fp==pytest.approx(.03)
    assert independent_two_fp==pytest.approx(.0009)
