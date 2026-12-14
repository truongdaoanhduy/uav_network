"""V252 opt-in propulsion-energy guard plus strict reset and updated renderer."""
from pathlib import Path

import numpy as np
import pytest

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.environment.rect_geometry_v234 import rect_point_distance
from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j, uav_step_energy_j

D = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs"
NEW = D / "scenario_v252_energy220k_h1200_h100_legacy12.yaml"
OLD = D / "scenario_v251_energy220k_h1200_h100_legacy12.yaml"


def arena(rows):
    return next(np.array([[x,y],[x+52.,y]],dtype=np.float32)
                for x in range(300,700,20) for y in range(300,700,20)
                if min(rect_point_distance(xx,y,b) for xx in (x,x+52.) for b in rows) > 25.0)


def test_energy_reserve_does_not_replace_actual_debit():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    world=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    cfg=world.params
    bound=world.full_step_reserve_j
    actual=[uav_step_energy_j(float(v),cfg.dt_s,dt_s=cfg.dt_s,
        tx_power_w=world.rf_max_w) for v in np.linspace(0,cfg.v_max_mps,101)]
    assert np.isfinite(bound) and all(0 < value <= bound for value in actual)
    assert min(actual) < bound  # reserve is a bound, not the debit each tick


def test_numpy_insolvent_uav_stays_stationary_and_a_live_peer_respects_spacing():
    cfg = load_scenario(NEW)
    w = ZhangXue7NodePacketEnv(cfg,seed=44)
    w.reset(seed=44)
    xy = arena(w.buildings)
    w.positions[:2,:2] = xy
    w.net.update_positions(w.positions)
    w.battery_j[0] = 10.0
    w.battery_j[1] = 300.0
    actions = np.zeros((6,2))
    actions[0,0], actions[1,0] = 15.0, -15.0
    _,_,_,_,done,_,info = w.step(actions,np.zeros(6,dtype=np.int32))
    assert not done and not info["safety_violation"]
    np.testing.assert_array_equal(w.positions[0,:2],xy[0])
    assert np.linalg.norm(w.positions[1,:2]-xy[0]) >= 50.0-1e-5
    assert w.battery_j[0] == 0 and not w.net.radio_alive[0]
    np.testing.assert_array_equal(w.velocities[0],0.0)
    expect = uav_step_energy_j(np.linalg.norm(w.velocities[1]), w.net.step_tx_airtime_us[1]/1.e6, tx_power_w=cfg.tx_power_w)
    assert w.battery_j[1] == pytest.approx(300.0-expect,abs=1e-4)


def warp_world(cfg=NEW, envs=1):
    wp = pytest.importorskip("warp")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    return wp, WarpParallelMissionV80(GPUWorldV80Params.from_yaml(cfg, envs=envs, device="cpu", seed=44))


def write(wp, a, index, values):
    host=a.numpy().copy()
    host[index]=values
    wp.copy(a,wp.array(host,dtype=a.dtype,device="cpu"))


def test_warp_insolvent_uav_cannot_move_transmit_or_sense_and_remains_an_obstacle():
    wp,w=warp_world()
    b,n=w.buffers,w.network.data
    xy=arena(w.build_wp.numpy())
    write(wp,b["positions"],(0,slice(2),slice(2)),xy)
    write(wp,b["pos_xy"],(0,slice(2),slice(None)),xy)
    write(wp,b["battery"],(0,slice(2)),[10.,300.])
    w._update_phy()
    w._observe()
    act=np.zeros((1,6,2),dtype=np.float32)
    act[0,0,0],act[0,1,0]=1.0,-1.0
    w.step(wp.array(act,dtype=wp.float32,device="cpu"),wp.zeros((1,6),dtype=wp.int32,device="cpu"))
    assert b["failed"].numpy()[0]==0
    np.testing.assert_array_equal(b["positions"].numpy()[0,0,:2],xy[0])
    assert np.linalg.norm(b["positions"].numpy()[0,1,:2]-xy[0]) >= 50.0-1e-5
    assert b["battery"].numpy()[0,0] == 0.0
    np.testing.assert_array_equal(b["velocities"].numpy()[0,0],0.0)
    assert n["radio_alive"].numpy()[0,0]==0 and n["tx_airtime"].numpy()[0,0]==0
    assert np.all(n["ledger_gen"].numpy()[0,0,0]<0)
    act_vel=b["velocities"].numpy()[0,1]
    expect=uav_step_energy_j(np.linalg.norm(act_vel),n["tx_airtime"].numpy()[0,1]/1.e6,tx_power_w=w.params.tx_power_w)
    assert b["battery"].numpy()[0,1] == pytest.approx(300.0-expect,abs=4e-5)


def test_warp_host_reset_rejects_nonbinary_before_mutation_and_renderer_reads_real_h110():
    wp,w=warp_world(envs=3)
    b=w.buffers
    for values in ([2,0,0], [1,.9,0], [1.,0.,0.], [-1,0,1], [256,0,0], [np.nan,0,0]):
        with pytest.raises(ValueError,match="0/1"):
            w.reset(values)
        np.testing.assert_array_equal(b["episode_id"].numpy(),[1,1,1])
    w.reset([False,True,False])
    np.testing.assert_array_equal(b["episode_id"].numpy(),[1,2,1])
    pytest.importorskip("matplotlib")
    from scripts.gpu.visualize_v242_real_reset import snapshot
    snap=snapshot(w)
    assert len(snap["target_cells"])==30
    assert {r["height_m"] for r in snap["building_footprints"]}=={110.0}
    assert {row[2] for row in snap["uav_positions"]}=={100.0}


def test_warp_energy_preflight_does_not_commit_battery_on_mac_overflow():
    wp,w=warp_world(envs=2)
    b,n=w.buffers,w.network.data
    a=wp.zeros((2,6,2),dtype=wp.float32,device="cpu")
    d=wp.zeros((2,6),dtype=wp.int32,device="cpu")
    w.step(a,d)
    write(wp,b["battery"],(0,0),10.0)
    write(wp,b["battery_comp"],(0,0),.125)
    keys=("positions","pos_xy","velocities","battery","battery_comp","episode_step")
    before={k:b[k].numpy().copy() for k in keys}
    clock=n["now"].numpy().copy()
    w.params.max_events=1
    w.step(a,d)
    np.testing.assert_array_equal(n["overflow"].numpy(),[1,1])
    assert np.all(n["now"].numpy()<clock+1_000_000)
    np.testing.assert_array_equal(b["termination_reason"].numpy(),[16,16])
    np.testing.assert_array_equal(b["reward"].numpy(),[-100.,-100.])
    assert n["radio_alive"].numpy()[0,0]==0
    for k,v in before.items():
        np.testing.assert_array_equal(b[k].numpy(),v,err_msg=k)


@pytest.mark.parametrize("substeps",[1,2])
def test_numpy_energy_preflight_does_not_commit_battery_on_mac_overflow(monkeypatch,substeps):
    cfg=load_scenario(NEW,(f"network_substeps={substeps}",))
    w=ZhangXue7NodePacketEnv(cfg,seed=44)
    w.reset(seed=44)
    w.battery_j[0]=10.0
    before=(w.battery_j.copy(),w.positions.copy(),w.velocities.copy(),w.t)
    # Under split MAC ticks, succeed in the first window and then fail at
    # midpoint. The tentative midpoint and retirement both stay uncommitted.
    outcomes=iter([False] if substeps==1 else [True,False])
    monkeypatch.setattr(w.net,"run_until_us",lambda _:next(outcomes))
    with pytest.raises(RuntimeError,match="event cap"):
        w.step(np.zeros((6,2)),np.zeros(6,dtype=np.int32))
    for a,b in zip((w.battery_j,w.positions,w.velocities,w.t),before):
        np.testing.assert_array_equal(a,b)
    assert not w.net.radio_alive[0]
