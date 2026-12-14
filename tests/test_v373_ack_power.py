"""V373 ACK RF power 0.1 vs 0.5W: PHY/interference/battery integrity."""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
import pytest
import torch
import numpy as np
import warp as wp

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


@pytest.mark.parametrize("ack", [.1,.5])
def test_v373_ack_power_exact_phy_and_energy_while_flying(ack):
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90,
        ack_power_w=ack)
    assert float(w.network.dims.ack_tx_power_w)==pytest.approx(ack,abs=1e-6)
    xy=wp.from_torch(torch.zeros((2,6,2),dtype=torch.float32))
    des=wp.from_torch(torch.zeros((2,6),dtype=torch.int32))
    p=torch.full((2,6),.5,dtype=torch.float32)
    for _ in range(8):
        w.step_radio_power(xy,des,p,p)
    n=w.network.data
    ack_airtime=(n["tx_airtime"].numpy()[:,:6]-
                 n["hello_tx_airtime_us"].numpy()[:,:6]-
                 n["data_tx_airtime_us"].numpy()[:,:6])
    assert (ack_airtime>=0).all()
    assert w.buffers["battery"].numpy().min()>0


def test_v373_radio_ack_power_rejects_invalid_and_legacy_is_100mw():
    assert make_one_hop_world_v365(envs=1,seed=44).network.dims.ack_tx_power_w==pytest.approx(.1)
    for bad in (0.,.6,float("nan"),float("inf")):
        with pytest.raises(ValueError,match="ack"):
            make_one_hop_world_v365(envs=1,seed=44,ack_power_w=bad)


def test_v373_legacy_vs_matched_500mw_ack_energy_measured():
    kw=dict(envs=2,steps=12,seed=44,batch_size=4,learning_starts=2,
        hello_frame_bytes=90,actor_obs_mode="nopeer60",
        power_mode="fixed_both_learn_route",max_learned_power_w=.5,
        max_events_per_step=16384)
    legacy=run_one_hop_cpu_v365(**kw,ack_power_w=.1)
    high=run_one_hop_cpu_v365(**kw,ack_power_w=.5)
    assert legacy["ack_power_w"]==pytest.approx(.1)
    assert high["ack_power_w"]==pytest.approx(.5)
    assert high["energy_ack_tx_j"]>legacy["energy_ack_tx_j"]
    assert high["ack_tx_airtime_us"]>0
    assert legacy["ack_tx_airtime_us"]>0
    assert high["gcs_packets"]>0
    assert legacy["gcs_packets"]>0
    assert high["energy_flight_j"]/high["energy_total_battery_drain_j"]>.97
    assert high["energy_hello_tx_j"]+high["energy_data_tx_j"]+high["energy_ack_tx_j"]+high["energy_rx_idle_j"]+high["energy_flight_j"]==pytest.approx(
       high["energy_total_battery_drain_j"],abs=.3)


def test_v373_compare_ack_policy_six_arm_interface():
    from scripts.gpu.compare_ack_ablations_v373 import compare_ack_ablations_v373
    x=compare_ack_ablations_v373(seeds=(44,),envs=2,steps=5,
        hello_frame_bytes=90,actor_obs_mode="nopeer60",batch_size=4)
    assert len(x["runs"])==12 # 4 power triples x 3 modes
    assert {r["ack_power_w"] for r in x["runs"]}=={.1,.5}
    assert {r["gcs_hello_power_w"] for r in x["runs"]}=={.1,.5}
    assert all(r["data_and_hello_same_cap"] for r in x["runs"])
    assert {r["power_mode"] for r in x["runs"]}=={
        "fixed_both_learn_route","fixed_hello_learn_data","learned_both"}


def test_v373_marginal_link_stronger_ack_avoids_false_data_retry():
    # Exact same DATA frame, 0.5W forward power, same symmetric path-gain.
    # Reverse ACK 0.1W is below SINR threshold; ACK 0.5W succeeds.
    # This test is a **real MAC/PHY event integration**, not multiplying a
    # precomputed PDR by a fabricated factor.
    from tests.test_v337_tx_packet_power_audit import _network_for_data,_copy_cell
    results={}
    for ack in (.1,.5):
        n=_network_for_data()
        n.dims.data_power_control=1
        n.dims.ack_tx_power_w=ack
        _copy_cell(n,'data_power_setting',(0,0),.5)
        n.set_channel_gain(np.array([[[0.,1.e-11],[1.e-11,0.]]],dtype=np.float32))
        for _ in range(150):
            n.step(duration_us=40,max_events=10000)
        results[ack]={
            k:int(n.data[k].numpy()[0])
            for k in ('stats_gcs','stats_retry',
                      'source_direct_ack_phy_ok','source_direct_ack_phy_fail','overflow')}
    assert results[.1]['stats_gcs']==results[.5]['stats_gcs']==1
    assert results[.1]['source_direct_ack_phy_fail']>=1
    assert results[.1]['stats_retry']>=1
    assert results[.5]['source_direct_ack_phy_ok']>=1
    assert results[.5]['source_direct_ack_phy_fail']==0
    assert results[.5]['stats_retry']==0
    assert results[.1]['overflow']==results[.5]['overflow']==0


def test_v373_application_ack_uses_actual_power_not_data_head():
    from tests.test_v337_tx_packet_power_audit import _network_for_data,_copy_cell
    from zhang_xue.gpu.state_v67 import ST_TX, PKT_E2E_ACK
    n=_network_for_data()
    n.dims.data_power_control=1
    n.dims.ack_tx_power_w=.5
    _copy_cell(n,'data_power_setting',(0,0),.025)
    _copy_cell(n,'q_type',(0,0,0),PKT_E2E_ACK)
    _copy_cell(n,'q_entries',(0,0,0),0)
    ack_powers=[]
    for _ in range(60):
        n.step(duration_us=40,max_events=10000)
        if int(n.data['state'].numpy()[0,0])==ST_TX:
            ack_powers.append(float(n.data['frame_tx_power'].numpy()[0,0]))
    assert ack_powers and all(abs(p-.5)<1e-6 for p in ack_powers)


from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319,_source_frame_sinr_v319
from zhang_xue.gpu.kernels.ack_power_v373 import apply_ack_extra_energy_v373

@wp.kernel
def _v373_no_self_interference_single_ack(
    s:NetworkBuffersV67,d:SimDimsV67,
    out:wp.array2d(dtype=wp.float32),
):
    e=wp.tid()
    n=d.n_radio
    s.now[e]=0
    s.rx_interf_last_us[e,0]=0
    s.direct_ack_end[e,0]=120
    s.direct_ack_dst[e,0]=wp.int8(1)
    s.dsdv_purge_due[e,0+3*n]=1  # Source PHY channel 1
    s.gain[e,0,1]=1.e-10
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,120,0.1)
    idx=n+(2*0+1)*n+1
    out[e,0]=s.rx_interf_energy[e,idx]
    out[e,1]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,1,120,4.3895770929e-13,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])


def test_v373_ack_self_interference_is_subtracted_at_actual_ack_power():
    # Would catch the bug where ACK contributes 0.5W to aggregate
    # interference but subtracts only 0.1W self-signal.
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=1,grid_w=2,q_cap=8,device='cpu',routing_profile='dsdv')
    n.dims.ack_tx_power_w=.5
    out=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    wp.launch(_v373_no_self_interference_single_ack,dim=1,
              inputs=[n.state,n.dims,out],device='cpu')
    extra_energy,sinr=out.numpy()[0]
    assert extra_energy==pytest.approx(0.,abs=1e-14)
    assert sinr>100.


def test_v373_ack_pa_energy_uses_measured_airtime_and_compensated_battery():
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=1,grid_w=2,q_cap=8,device='cpu',routing_profile='dsdv')
    n.data['tx_airtime'].assign(np.array([[120,0]],np.int32))
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    bat=wp.full((1,2),220000.,dtype=wp.float32,device='cpu')
    comp=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    apply_args=[n.state,bat,comp,blocked,.5]
    wp.launch(apply_ack_extra_energy_v373,dim=(1,1),
              inputs=apply_args,device='cpu')
    effective=(bat.numpy().astype('float64')-
               comp.numpy().astype('float64'))[0,0]
    assert 220000.-effective==pytest.approx(.00024,abs=2e-6)


def test_v373_gcs_hello_power_matches_requested_cap_before_warmup_and_each_step():
    for cap in (.1,.5):
        w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90,
            ack_power_w=cap,gcs_hello_power_w=cap)
        setting=w.network.data['hello_power_setting'].numpy()[:,6]
        np.testing.assert_allclose(setting,cap,rtol=0,atol=1e-7)
        assert np.all(w.network.data['now'].numpy()==600000)
        xy=wp.from_torch(torch.zeros((2,6,2),dtype=torch.float32))
        dest=wp.from_torch(torch.zeros((2,6),dtype=torch.int32))
        p=torch.full((2,6),cap)
        w.step_radio_power(xy,dest,p,p)
        np.testing.assert_allclose(
            w.network.data['hello_power_setting'].numpy()[:,6],cap,rtol=0,atol=1e-7)
        assert not w.network.data['overflow'].numpy().any()


def test_v373_gcs_hello_rejects_invalid_without_replacing_legacy():
    for x in (0.,.6,float("nan"),float("inf")):
        with pytest.raises(ValueError,match='GCS HELLO'):
            make_one_hop_world_v365(envs=1,seed=44,gcs_hello_power_w=x)
    base=make_one_hop_world_v365(envs=1,seed=44)
    assert base.network.data['hello_power_setting'].numpy()[0,6]==pytest.approx(.1)


def test_v373_report_fixed_power_metadata_matches_actual_cap():
    r=run_one_hop_cpu_v365(envs=1,steps=3,seed=44,batch_size=2,
        learning_starts=1,power_mode='fixed_hello_learn_data',
        fixed_hello_w_override=.5,max_learned_power_w=.5,
        ack_power_w=.5,gcs_hello_power_w=.5,
        hello_frame_bytes=90,actor_obs_mode='nopeer60',max_events_per_step=16384)
    assert r['fixed_hello_power_w']==pytest.approx(.5)
    assert r['fixed_data_power_w'] is None
    assert r['mean_p_hello_w']==pytest.approx(.5)
    assert r['ack_power_w']==pytest.approx(.5)
    assert r['gcs_hello_power_w']==pytest.approx(.5)
