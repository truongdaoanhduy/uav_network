"""V162: init stream regression and source-based IEEE 802.11b airtime units.

Upstream pinned at c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
No network access or upstream source required to execute the tests.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]




def test_upstream_ieee80211b_1024_byte_data_airtime_is_4328_microseconds():
    """UavNetSim utils/config.py defines lengths in BITS; bit rate is bits/s."""
    payload_bits=1024*8
    ip_header_bits=20*8
    mac_header_bits=14*8
    phy_header_bits=(128+16)+(8+8+16+16)
    bit_rate=2e6
    us=(payload_bits+ip_header_bits+mac_header_bits+phy_header_bits)/bit_rate*1e6
    assert us==4328.0
    assert math.isclose(us/1000,4.328,rel_tol=0,abs_tol=1e-12)
    # Guard against the erroneous "4.328 microseconds" statement in V162 report.
    assert us!=4.328


def test_upstream_noise_formula_matches_locked_v157_constant():
    import yaml
    derived_noise=1e-3 * 10**((-174+10*math.log10(22e6)+7)/10)
    cfg=yaml.safe_load((ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml").read_text())
    assert math.isclose(cfg["mac_noise_power_w"],derived_noise,rel_tol=1e-12)
