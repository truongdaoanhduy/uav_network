"""Numerical PHY parity against genuine pinned UavNetSim phy/a2a.py.

The LoS/NLoS gain formula is exact to float32 precision. Obstacle placement,
blackout rules, 1-second geometry sampling and SimPy scheduling are *not*
covered by the formula comparison.
"""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE

UP=Path(__file__).resolve().parents[1]/'third_party/UavNetSim'


def _source_gain(distances, *, los):
    program='''import json
from phy.a2a import path_gain
from utils import config
print(json.dumps([path_gain(float(d),config.CARRIER_FREQUENCY,
        config.LOS_A2A_MODEL if {los} else config.NLOS_A2A_MODEL, {los})
    for d in {distances}]))
'''.format(los='True' if los else 'False',distances=repr(list(distances)))
    return json.loads(subprocess.check_output([sys.executable,'-c',program],
                cwd=UP,text=True))


@pytest.mark.parametrize('dist',[1.,50.,100.,333.,800.])
def test_original_uavnetsim_a2a_los_matches_warp_cpu_pathgain(dist):
    source=_source_gain([dist],los=True)[0]
    pos=np.array([[[0.,0.,50.],[dist,0.,50.]]],np.float32)
    gain=compute_channel_gain_v67_np(
        pos,buildings=[],blackout_centers=[],blackout_r=0,
        grid_w=20,cell_size_m=50.,obstacle_model='uavnetsim_a2a',
    )
    assert float(gain[0,0,1])==pytest.approx(source,rel=1e-6)
    assert gain[0,0,1]==gain[0,1,0]


@pytest.mark.parametrize('dist',[50.,100.,333.,800.])
def test_original_uavnetsim_a2a_nlos_matches_warp_cpu_pathgain(dist):
    source=_source_gain([dist],los=False)[0]
    pos=np.array([[[0.,0.,50.],[dist,0.,50.]]],np.float32)
    # Custom mission's 3-D rectangle blocks LoS on segment, so only test the
    # original source's NLoS power formula, NOT geometry equivalence.
    buildings=np.array([[dist/2.,0.,5.,-5.,110.]],np.float32)
    gain=compute_channel_gain_v67_np(
        pos,buildings=buildings,blackout_centers=[],blackout_r=0,
        grid_w=20,cell_size_m=50.,obstacle_model='uavnetsim_a2a',
    )
    assert float(gain[0,0,1])==pytest.approx(source,rel=1e-6)
    assert gain[0,0,1]==gain[0,1,0]


def test_80211b_and_mission_channel_cadence_are_explicit():
    from zhang_xue.gpu.state_v67 import HELLO_V89_TX_US,UPSTREAM_HELLO_US
    from zhang_xue.communication.common import HELLO_TELEMETRY_BYTES,US_PER_BYTE
    from scripts.gpu.audit_v314_uavnetsim_conformance import audit
    j=audit()
    assert j['verdict']=='SOURCE_CONFIG_AND_SELECTED_FORMULAS_MATCH'
    assert j['full_simpy_warp_equivalence'] is False
    assert len(j['numeric_mismatch'])==0
    assert len(j['numeric_conformance'])>=29
    assert SOURCE['channel_snapshot_interval_us']==100000
    assert SOURCE['channel_snapshot_displacement_m']==1.
    assert SOURCE['default_routing_protocol']=='Greedy'
    assert SOURCE['default_channel_mode']=='online'
    assert SOURCE['hello_packet_bytes']==90
    assert HELLO_TELEMETRY_BYTES==20
    assert UPSTREAM_HELLO_US==360
    assert HELLO_V89_TX_US==UPSTREAM_HELLO_US+20*US_PER_BYTE==440
