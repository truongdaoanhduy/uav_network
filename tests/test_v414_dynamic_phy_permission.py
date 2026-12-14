"""Selecting moving PHY must preserve the caller's explicit CUDA guard."""
from dataclasses import replace
import pytest
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.v411_dynamic_phy_config import apply_phy_optin_v411


def test_moving_phy_does_not_grant_unverified_cuda_permission():
    params = make_one_hop_world_v365(envs=1,device="cpu",neighbor82_v377=True,
        hello_frame_bytes=82).params
    assert params.allow_unverified_cuda_v330 is False
    selected = apply_phy_optin_v411(params, True, 10)
    assert selected.source_dynamic_phy_v330 is True
    assert selected.allow_unverified_cuda_v330 is False
    with pytest.raises(ValueError,match="allow_unverified_cuda_v330"):
        replace(selected,device="cuda:0").validate()
    explicit = replace(params,allow_unverified_cuda_v330=True)
    assert apply_phy_optin_v411(explicit,True,10).allow_unverified_cuda_v330 is True
