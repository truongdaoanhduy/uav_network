"""V411 opt-in moving-PHY argument validation, isolated from the long V365 factory."""
from dataclasses import replace


def validate_factory_rf_opts_v411(dynamic, slices, multichannel, anti_farm):
    if type(dynamic) is not bool:
        raise ValueError("source_dynamic_phy_v411 must be boolean")
    if type(slices) is not int or slices not in (10, 20, 50, 100):
        raise ValueError("dynamic_phy_slices_v411 must be 10,20,50,100")
    if type(multichannel) is not bool:
        raise ValueError("source_multichannel must be boolean")
    if type(anti_farm) is not bool:
        raise ValueError("dsdv_anti_farm_v394 must be bool")


def apply_phy_optin_v411(params, dynamic, slices):
    if not dynamic:
        return params
    return replace(
        params,
        source_dynamic_phy_v330=True,
        allow_unverified_cuda_v330=True,
        dynamic_phy_slices_v411=slices,
    )
