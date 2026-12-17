"""CUDA12 driver must select the pinned CUDA12-compatible Warp wheel."""
import pytest


def test_observed_vast_driver_570_selects_cu12_without_upgrading_driver():
    from scripts.maintenance.install_warp_compat import requirement_for_driver
    assert requirement_for_driver("570.195.03") == (
        "https://github.com/NVIDIA/warp/releases/download/v1.20.1/"
        "warp_lang-1.20.1%2Bcu12-py3-none-manylinux_2_28_x86_64.whl#sha256=14042fd2f40010f0a1a2cc4d1e5458b27612861a23585127ea34c826b822014f")


def test_cuda13_driver_keeps_the_exact_verified_cuda12_build():
    from scripts.maintenance.install_warp_compat import requirement_for_driver
    from scripts.maintenance.install_warp_compat import CU12_WHEEL
    assert requirement_for_driver("580.95.05") == CU12_WHEEL


def test_invalid_or_pre_cuda12_driver_does_not_silently_select_wrong_binary():
    from scripts.maintenance.install_warp_compat import requirement_for_driver
    for value in ("", "unknown", "510.60.00"):
        with pytest.raises(ValueError):
            requirement_for_driver(value)

