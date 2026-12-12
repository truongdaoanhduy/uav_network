"""V372 tests fixed-both learned XY/recipient and energy decomposition for 6 RF arms."""
from __future__ import annotations
import pytest
import torch
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

@pytest.mark.parametrize("cap", [.1,.5])
def test_three_modes_actual_policy_heads_and_fixed_power(cap):
    m=HybridMATD3V344(obs_dim=60,seed=44,max_learned_power_w=cap,
        fixed_hello_power_w=cap,fixed_data_power_w=cap)
    assert m.actor_policy_cont_dim==2
    assert m.actors[0][-1].out_features==10  # XY2 + destination logits8
    inp=torch.zeros((2,6,60));inp[...,9]=1;inp[...,-8]=1
    a=m.act(inp,epsilon=.25)
    assert a['continuous'].shape==(2,6,4)
    fixed=2*(cap-.025)/(.5-.025)-1
    torch.testing.assert_close(a['continuous'][...,2:],torch.full((2,6,2),fixed))
    expected=m._target_actions(inp)
    torch.testing.assert_close(expected[...,2:4],torch.full((2,6,2),fixed))
    assert bool((a['one_hot'].sum(-1)==1).all())


@pytest.mark.parametrize("cap", [.1,.5])
@pytest.mark.parametrize("mode,h_dim,d_dim",[
    ("fixed_both_learn_route",False,False),
    ("fixed_hello_learn_data",False,True),
    ("learned_both",True,True)])
def test_six_arms_real_world_while_moving_and_sending(cap,mode,h_dim,d_dim):
    r=run_one_hop_cpu_v365(
       envs=3,steps=9,seed=44,batch_size=6,learning_starts=2,
       updates_per_step=1,hello_frame_bytes=90,actor_obs_mode="nopeer60",
       power_mode=mode,max_learned_power_w=cap,
       fixed_hello_w_override=cap if mode=='fixed_hello_learn_data' else None)
    assert r["training_updates"]==7
    assert r["hello_power_learned"]==h_dim
    assert r["data_power_learned"]==d_dim
    assert r["max_p_hello_setting_w"]<=cap+1e-6
    assert r["max_p_data_setting_w"]<=cap+1e-6
    assert r["gcs_packets"]+r["peer_packets"]>0
    assert r["total_uav_distance_m"]>0
    assert r["energy_total_battery_drain_j"]>0
    physical=["energy_flight_j","energy_hello_tx_j","energy_data_tx_j",
        "energy_ack_tx_j","energy_rx_idle_j","energy_radio_unattributed_j"]
    assert all(r[k]>=-1e-4 for k in physical)
    assert sum(r[k] for k in physical)==pytest.approx(r["energy_total_consumed_j"],abs=1e-5)
    reconciled=sum(r[k] for k in physical)+r["energy_retired_reserve_j"]+r["energy_battery_rounding_j"]
    assert reconciled==pytest.approx(r["energy_total_battery_drain_j"],abs=1e-5)
    assert r["energy_flight_j"]/r["energy_total_battery_drain_j"]>.97
    if not h_dim:
        assert r["mean_p_hello_w"]==pytest.approx(cap,abs=1e-6)
    if not d_dim:
        assert r["mean_p_data_w"]==pytest.approx(cap,abs=1e-6)


def test_fixed_both_invalid_independent_fixed_data():
    with pytest.raises(ValueError,match="fixed_data"):
        HybridMATD3V344(obs_dim=60,fixed_data_power_w=.1)
    with pytest.raises(ValueError,match="fixed DATA"):
        HybridMATD3V344(obs_dim=60,fixed_data_power_w=.6,
                          fixed_hello_power_w=.1)


def test_all_six_ablation_output_and_denominators():
    from scripts.gpu.compare_rf_six_arm_v372 import compare_six_v372
    r=compare_six_v372(seeds=(44,),envs=2,steps=6,hello_frame_bytes=90,
                       actor_obs_mode="nopeer60",batch_size=4)
    assert len(r["runs"])==6
    assert set(r["by_cap_w"])=={"0.1","0.5"}
    for cap in (.1,.5):
        rows=[x for x in r["runs"] if x["max_rf_w"]==cap]
        assert len(rows)==3
        assert {x["power_mode"] for x in rows}=={
            "fixed_both_learn_route","fixed_hello_learn_data","learned_both"}
        for row in rows:
            assert row["energy_flight_j"]>0
            assert row["total_uav_distance_m"]>0
        for arm in r["by_cap_w"][str(cap)].values():
            assert sum(arm["battery_fraction_percent"].values())==pytest.approx(100.,abs=1e-5)
            assert "energy_ack_tx_j" in arm["battery_fraction_percent"]
            assert "energy_other_tx_j" not in arm["battery_fraction_percent"]


@pytest.mark.parametrize("power", [.1,.5])
def test_fixed_both_orbit_moves_and_transmits_real_data(power):
    from scripts.gpu.moving_network_endurance_v372 import orbit_until_empty_v372
    r=orbit_until_empty_v372(power_w=power,frame_bytes=90,seed=44,
                              extended_horizon=1800,step_limit=60)
    assert r["moving_steps"]==60
    assert r["distance_total_m"]>500
    assert r["steps_with_actual_data_rf_transmission"]>=50
    assert r["gcs_delivered"]>0
    assert r["data_airtime_us"]>0
    assert r["hello_airtime_us"]>0
    assert sum(r["energy_components_j"].values())==pytest.approx(
        r["energy_total_battery_drain_j"],abs=.01)
    assert r["energy_component_percent"]["flight_propulsion_plus_avionics"]>99.


@pytest.mark.parametrize("cap", [.1,.5])
def test_both_rf_actual_world_phy_settings_receive_same_cap(cap):
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    import warp as wp
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=110)
    p=torch.full((2,6),cap,dtype=torch.float32)
    act=wp.from_torch(torch.zeros((2,6,2),dtype=torch.float32))
    dest=wp.from_torch(torch.zeros((2,6),dtype=torch.int32))
    w.step_radio_power(act,dest,p,p)
    h=w.network.data["hello_power_setting"].numpy()[:,:6]
    d=w.network.data["data_power_setting"].numpy()[:,:6]
    assert h.max()==pytest.approx(cap,abs=1e-6)
    assert h.min()==pytest.approx(cap,abs=1e-6)
    assert d.max()==pytest.approx(cap,abs=1e-6)
    assert d.min()==pytest.approx(cap,abs=1e-6)
    assert bool((w.network.data["hello_tx_airtime_us"].numpy()[:,:6]>0).any())
