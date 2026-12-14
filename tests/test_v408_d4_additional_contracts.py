"""V408 additional invariants: multichannel RX airtime interval union and source contract hygiene."""
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384

@wp.kernel
def both_channels(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    for tx in range(2):
        s.state[e,tx]=wp.int8(ST_TX)
        s.next_hop[e,tx]=wp.int8(2)
        s.gain[e,tx,2]=1.e-4
        s.dsdv_purge_due[e,tx+2*d.n_radio]=1 if tx==0 else 6
    s.rx_interf_last_us[e,0]=0
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,e,500,0.1,1.e-11)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_02_two_independent_channels_charge_one_rx_interval(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('Vast only')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device=device,
        q_cap=8,routing_profile='neighbor82',neighbor82_v377=True,
        enable_peer_telemetry=True,source_multichannel=True)
    n.dims.radio_listen_energy=1
    wp.launch(both_channels,1,[n.state,n.dims],device=device)
    arr=n.data
    assert int(arr['rx_decoded_airtime_us'].numpy()[0,2])==500
    assert int(arr['tx_union_airtime_us_v388'].numpy()[0,0])==500
    assert int(arr['tx_union_airtime_us_v388'].numpy()[0,1])==500

def test_d4_07_v406_Kahan_preflight_is_live_v80():
    p=Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/mission_v80.py'
    s=p.read_text()
    assert 'snapshot_preflight_v400' in s
    assert 'mute_unfunded_v400' in s
    assert 'snapshot_preflight_v383' not in s

def test_d4_13_overflow_is_checked_after_every_arm_idle():
    p=Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py'
    import ast
    tree=ast.parse(p.read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Name) and n.func.id=='_arm_idle_v67']
    assert len(calls)==2
    guarded=set()
    for node in ast.walk(tree):
        for field in ('body','orelse','finalbody'):
            body=getattr(node,field,None)
            if not isinstance(body,list):continue
            for current,after in zip(body,body[1:]):
                if not isinstance(current,ast.Expr) or current.value not in calls:continue
                assert isinstance(after,ast.If), 'arm_idle must immediately check overflow'
                assert any(isinstance(n,ast.Attribute) and n.attr=='overflow'
                           for n in ast.walk(after.test))
                assert any(isinstance(n,(ast.Return,ast.Break)) for n in ast.walk(after))
                guarded.add(current.value.lineno)
    assert guarded=={call.lineno for call in calls}


def test_d4_19_dsdv_relay_propagates_blackout_extension_is_false_positive():
    src=Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py'
    s=src.read_text()
    assert 'q_expiry[e,rx,ns + 3*dims.q_cap]' in s
    assert 'q_expiry[e,tx,slot + 3*dims.q_cap]' in s

def test_d4_12_awake_radio_policy_is_deliberate():
    src=Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py'
    s=src.read_text()
    assert 'listen=idle_w*listen_s+(rx_w-idle_w)*decoded_s' in s
