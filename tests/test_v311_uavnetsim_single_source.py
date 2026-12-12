"""V311 contract: upstream source generates the ONLY Warp borrowed-network values."""
from __future__ import annotations
import subprocess
import sys
import os
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'research/zhang_xue/src'
UP=ROOT/'third_party/UavNetSim'


def test_generated_source_is_current_and_reproducible():
    clean_env=os.environ.copy()
    clean_env.pop('PYTHONPATH',None)
    p=subprocess.run([sys.executable,'scripts/gpu/generate_v311_uavnetsim_source.py','--check'],
                     cwd=ROOT, env=clean_env, capture_output=True,text=True)
    assert p.returncode==0, p.stdout+p.stderr


def test_derived_warp_constants_equal_upstream_import():
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE, SOURCE_PIN
    from zhang_xue.gpu import state_v67 as s
    from zhang_xue.gpu.kernels.phy_v67 import G0_1M, EXCESS_NLOS_LIN
    from zhang_xue.communication import common as c
    import math
    assert SOURCE_PIN == 'c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
    assert s.UAVNETSIM_TX_POWER_W == SOURCE['tx_power_w']
    assert s.UAVNETSIM_NOISE_W == pytest.approx(SOURCE['noise_w'], rel=1e-13)
    assert s.UAVNETSIM_CCA_W == pytest.approx(SOURCE['cca_w'], rel=1e-13)
    assert s.UAVNETSIM_SNR_TH_LIN == pytest.approx(SOURCE['sinr_linear'], rel=1e-13)
    assert (s.DIFS_US,s.SIFS_US,s.SLOT_US,s.CW_MIN,s.MAX_RETX,s.PKT_TTL_US)==(
        SOURCE['difs_us'],SOURCE['sifs_us'],SOURCE['slot_us'],
        SOURCE['cw_min'],SOURCE['max_retx'],SOURCE['packet_lifetime_us'])
    assert s.UPSTREAM_DATA_HEADER_US==SOURCE['lower_header_us']
    assert s.HELLO_INT_US==SOURCE['hello_interval_us']
    assert s.HELLO_V89_TX_US==SOURCE['hello_airtime_us']+c.HELLO_TELEMETRY_BYTES*c.US_PER_BYTE
    assert c.UAVNETSIM_QUEUE_CAP_PKTS == SOURCE['queue_cap']
    assert c.LOWER_HEADERS_B == SOURCE['lower_header_bytes']
    assert c.US_PER_BYTE==SOURCE['us_per_byte']
    assert c.MAC_ACK_BYTES==SOURCE['ack_bytes']
    assert c.DIFS_US == SOURCE['difs_us']
    assert c.SIFS_US == SOURCE['sifs_us']
    assert c.SLOT_US == SOURCE['slot_us']
    assert G0_1M==pytest.approx((SOURCE['light_speed_m_s']/(4*math.pi*SOURCE['frequency_hz']))**2,rel=1e-14)
    assert EXCESS_NLOS_LIN == pytest.approx(10**(-SOURCE['a2a_nlos_extra_loss_db']/10),rel=1e-14)
    assert SOURCE['queue_cap'] == 200


def test_v311_launcher_inherits_v309_and_freezes_custom_source():
    from scripts.gpu.run_v311_uavnetsim_single_source import build_command
    cmd=build_command(['--algorithm','matd3','--envs','2','--steps','2','--output','/tmp/v311_test.json'])
    assert '--v309-uavnetsim-borrowed-core' in cmd
    assert '--v311-uavnetsim-single-source' in cmd
    with pytest.raises(ValueError):
        build_command(['--scenario-set','tx_power_w=0.9'])


def test_preflight_refuses_borrowed_parameter_override():
    from scripts.gpu.v311_uavnetsim_single_source import verify_v311_single_source, apply_v311_source_defaults
    from scripts.gpu.v309_uavnetsim_borrowed_contract import read_pinned_upstream
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE
    p=GPUWorldV80Params.from_yaml(
        ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml',
        envs=1, device='cpu',seed=44, **apply_v311_source_defaults())
    evidence=verify_v311_single_source(ROOT,p)
    assert evidence['source_pin']==SOURCE['source_pin']
    assert evidence['result']=='PASS_SOURCE_BOUND'
    p.tx_power_w=0.09
    with pytest.raises(ValueError,match='tx_power_w'):
        verify_v311_single_source(ROOT,p,skip_upstream_scan=True)


def test_generated_source_tampering_fails_closed(tmp_path, monkeypatch):
    # Tamper a temporary generated artifact, not the real source checkout.
    from scripts.gpu import generate_v311_uavnetsim_source as generator
    target=tmp_path/'generated.py'
    monkeypatch.setattr(generator,'OUTPUT',target)
    assert generator.main([])==0
    assert generator.main(['--check'])==0
    target.write_text(target.read_text()+'\n# unauthorized manual change\n')
    assert generator.main(['--check'])==2


def test_upstream_expected_mission_differences_remain_explicit():
    from scripts.gpu.v311_uavnetsim_single_source import PROJECT_EXTENSIONS
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE
    assert SOURCE['default_routing_protocol']=='Greedy'
    assert SOURCE['default_channel_mode']=='online'
    assert SOURCE['default_payload_bytes']==1024
    assert SOURCE['hello_packet_bytes']==90
    assert len(PROJECT_EXTENSIONS)>=4
