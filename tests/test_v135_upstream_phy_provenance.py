"""V135 primary-source IEEE 802.11b PHY provenance and scenario semantics.

Exact current upstream UavNetSim master:
  utils/config.py blob d239a085946d3ce59c528b39fac8fafa1a880762
  utils/ieee_802_11.py blob 587076f66e4fe6a5f8e8287ad7f6fb76213e3472
These are source settings, NOT proof of full protocol parity or dated release.
"""
from __future__ import annotations
import math
from pathlib import Path
import pytest

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.configuration import make_uavnetsim_reference_config

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/"research/zhang_xue/configs"

def upstream_80211b_noise_w(bandwidth_hz:float=22.0e6,
                           density_dbm_hz:float=-174.0,
                           noise_figure_db:float=7.0)->float:
    return 1.0e-3*10.0**((density_dbm_hz+10*math.log10(bandwidth_hz)
                         +noise_figure_db)/10.0)

def test_v103_noise_matches_UPSTREAM_uavnetsim_reference_and_not_stress():
    expected=upstream_80211b_noise_w()
    v103=load_scenario(CFG/"scenario_v103_ds_only_1km.yaml")
    assert expected==pytest.approx(4.38957709293155e-13,rel=1e-12)
    assert v103.mac_noise_power_w==pytest.approx(expected,rel=1e-12)
    assert make_uavnetsim_reference_config().mac_noise_power_w==pytest.approx(expected,rel=1e-12)
    assert v103.tx_power_w==pytest.approx(0.1)
    assert v103.mac_cca_threshold_dbm==-82.0
    assert v103.mac_snr_threshold_db==6.0

def test_v105_is_experimental_high_noise_not_uavnetsim_default():
    v105=load_scenario(CFG/"scenario_v105_ds_rf_stress_1km.yaml")
    reference=upstream_80211b_noise_w()
    assert v105.mac_noise_power_w==pytest.approx(4.0e-11)
    assert 90.0<v105.mac_noise_power_w/reference<92.0
    assert 19.0<10.0*math.log10(v105.mac_noise_power_w/reference)<20.0
    assert v105.belief_inference_mode=="dempster_shafer"
    assert v105.enable_peer_dissemination and v105.enable_data_mule_forwarding
    assert not v105.enable_tx_power_control

def test_upstream_80211b_source_spec_requires_no_assumed_SimPy_parity():
    # Upstream default: ROUTING_PROTOCOL='Greedy', CHANNEL_MODE='online',
    # 10 UAVs, 600m map. V133 uses 6 UAV+GCS, 1000m, HELLO_DV routing,
    # Warp surrogate and cylinder/blackout propagation. A PHY-equivalent
    # noise reference does not imply packet-event parity.
    cfg=load_scenario(CFG/"scenario_v103_ds_only_1km.yaml")
    assert cfg.num_uavs==6
    assert cfg.map_size_m==1000.0
    assert cfg.rf_obstacle_model=="multi_obstacle"
    assert cfg.mac_noise_power_w!=4.0e-11
