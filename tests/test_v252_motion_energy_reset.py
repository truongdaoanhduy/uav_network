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
    assert not load_scenario(OLD).energy_full_step_preflight
    cfg = load_scenario(NEW)
    bound = steady_full_step_reserve_j(cfg.v_max_mps, cfg.dt_s, cfg.tx_power_w)
    assert bound == pytest.approx(219.427296875)
    assert all(uav_step_energy_j(float(v), 1.0, tx_power_w=cfg.tx_power_w) < bound
               for v in np.linspace(0, 15, 101))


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
