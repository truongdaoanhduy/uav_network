"""V392 actual Warp MAC ACK: receiver source, PHY success and carried power."""
import numpy as np
import pytest
from tests.test_v337_tx_packet_power_audit import _network_for_data, _copy_cell
from zhang_xue.gpu.state_v67 import NEVER_US


def _roll(ack_power,*,switch_during_frame=False):
    n=_network_for_data()
    n.dims.ack_power_control_v392=1
    n.dims.data_power_control=1
    _copy_cell(n,'data_power_setting',(0,0),.1)
    _copy_cell(n,'ack_power_setting_v392',(0,0),.025)  # sender's power must NOT affect ACK
    _copy_cell(n,'ack_power_setting_v392',(0,1),ack_power)  # GCS is actual ACK emitter in probe
    n.set_channel_gain(np.array([[[0.,3e-11],[3e-11,0.]]],np.float32))
    freeze=None
    steps=0
    for k in range(170):
        n.step(duration_us=40,max_events=10000)
        starts=n.data['direct_ack_end'].numpy()[0]
        now=n.data['now'].numpy()[0]
        active=[i for i,expiry in enumerate(starts) if now<expiry<NEVER_US]
        if active and freeze is None:
            idx=active[0]
            freeze=float(n.data['direct_ack_power_v392'].numpy()[0,idx])
            if switch_during_frame:
                _copy_cell(n,'ack_power_setting_v392',(0,1),.025 if ack_power==.1 else .1)
        steps=k+1
    out={k:int(n.data[k].numpy()[0]) for k in (
        'stats_gcs','stats_retry','source_direct_ack_phy_ok',
        'source_direct_ack_phy_fail','overflow')}
    return out,freeze,n


def test_actual_receiver_ack_phy_power_affects_retries():
    low,lp,nlow=_roll(.025)
    high,hp,nhigh=_roll(.1)
    assert lp==pytest.approx(.025,abs=1e-6)
    assert hp==pytest.approx(.1,abs=1e-6)
    assert low['stats_gcs']==high['stats_gcs']==1
    assert low['stats_retry']>=1 and low['source_direct_ack_phy_fail']>=1
    assert high['stats_retry']==0 and high['source_direct_ack_phy_ok']>=1
    assert low['overflow']==high['overflow']==0


def test_ack_sidecar_power_is_frozen_across_actor_step_boundary():
    same,sp,_=_roll(.1,switch_during_frame=False)
    switched,wp,_=_roll(.1,switch_during_frame=True)
    assert sp==wp==pytest.approx(.1,abs=1e-6)
    # ACK power setting changes *while* ACK is flying, current ACK must stay 100mW.
    assert same['source_direct_ack_phy_ok']>=1
    assert switched['source_direct_ack_phy_ok']>=1
    assert switched['stats_retry']==same['stats_retry']==0


def test_actual_ack_energy_matches_power_latched_at_transmission():
    n=_network_for_data()
    n.dims.ack_power_control_v392=1
    _copy_cell(n,'ack_power_setting_v392',(0,1),.05)
    n.set_channel_gain(np.array([[[0.,1e-9],[1e-9,0.]]],np.float32))
    n.step(duration_us=5500,max_events=10000)
    ack_us=int(n.data['tx_airtime'].numpy()[0,1])
    extra=float(n.data['ack_extra_energy_j_v392'].numpy()[0,1])
    assert ack_us>=120
    assert extra==pytest.approx((.05-.1)*5*ack_us*1e-6,rel=1e-4,abs=3e-8)
    assert n.data['overflow'].numpy()[0]==0
