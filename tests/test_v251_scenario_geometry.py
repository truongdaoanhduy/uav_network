"""V251 uses actual 110 m roofs in 100 m flight geometry, without changing V249."""
from pathlib import Path

import numpy as np
import pytest

from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.environment.rect_geometry_v234 import building_segment_hits
from zhang_xue.gpu.kernels.roof_diffraction_v250 import roof_loss_rect_db

D = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs"
LEGACY = D / "scenario_v251_energy220k_h1200_h100_legacy12.yaml"
ROOFTOP = D / "scenario_v251_energy220k_h1200_h100_rooftop.yaml"
BASE = D / "scenario_v249_energy220k_h1200.yaml"


def test_presets_paired_except_rf_and_height_vs_legacy_reference():
    from dataclasses import asdict

    a, b, old = (asdict(load_scenario(p)) for p in (LEGACY, ROOFTOP, BASE))
    assert [k for k in a if a[k] != b[k]] == ["rf_obstacle_model"]
    assert {k for k in a if a[k] != old[k]} == {"uav_alt_m", "rect_building_height_m"}
    assert (a["fov_radius_m"], a["pd"], a["pf"], a["safety_horizon_s"]) == (50.0, .9, .1, 1200)


def test_cpu_explicit_rectangle_height_changes_A2A_and_camera_rays():
    a, b = (124., 125., 100.), (75., 125., 100.)
    ground = (75., 125., 0.)
    legacy = (119., 125., 2., -5.)
    high = (*legacy, 110.)
    for end in (b, ground):
        assert not building_segment_hits(a, end, legacy)
        assert building_segment_hits(a, end, high)
    assert roof_loss_rect_db(a, b, legacy) == 0.0
    assert roof_loss_rect_db(a, b, high) > 10.0
    env = ZhangXue7NodePacketEnv(load_scenario(LEGACY), seed=44)
    env.reset(seed=44)
    assert np.all(env.positions[:6, 2] == 100.0)
    assert all(len(bld) == 5 and bld[4] == 110.0 for bld in env.buildings)
    _, _, _, reward, done, trunc, _ = env.step(np.zeros((6, 2)), np.zeros(6, dtype=np.int32))
    assert np.isfinite(reward) and not done and not trunc


def test_warp_v251_selective_reset_preserves_height_and_keeps_blackout_cells_legal():
    pytest.importorskip("warp")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    def init(cfg):
        return WarpParallelMissionV80(GPUWorldV80Params.from_yaml(cfg, envs=3, device="cpu", seed=44))

    old, new, roof_model = (init(c) for c in (BASE, LEGACY, ROOFTOP))
    b_old, b_new = old.build_wp.numpy(), new.build_wp.numpy()
    assert b_old.shape == (45, 4) and b_new.shape == (45, 5)
    np.testing.assert_array_equal(b_new[:, :4], b_old)
    np.testing.assert_array_equal(b_new[:, 4], 110.0)
    np.testing.assert_array_equal(new.buffers["truth"].numpy(), old.buffers["truth"].numpy())
    np.testing.assert_array_equal(new.buffers["truth"].numpy(), roof_model.buffers["truth"].numpy())
    np.testing.assert_array_equal(new.buffers["positions"].numpy()[:, :6, 2], 100.0)
    assert (new.obstacle_model_id, roof_model.obstacle_model_id) == (1, 3)
    xy = np.stack([(np.arange(400) % 20 + .5)*50., (np.arange(400)//20 + .5)*50.], axis=-1)
    blackouts = new.blackout_wp.numpy().reshape(3,7,3)
    centers = (blackouts[:, :, :2] + .5) * 50.
    in_bo = (((xy[None,None] - centers[:,:,None])**2).sum(-1) <= blackouts[:,:,2,None]**2).any(1)
    legal = new.buffers["target_legal_mask"].numpy().astype(bool)
    truth = new.buffers["truth"].numpy().astype(bool)
    assert np.any(legal & in_bo) and np.any(truth & in_bo)
    new.reset(np.array([0,1,0], np.uint8))
    np.testing.assert_array_equal(new.build_wp.numpy()[:, 4], 110.0)


def test_warp_changes_A2A_rf_and_camera_occlusion_when_roof_increases():
    wp = pytest.importorskip("warp")
    from zhang_xue.gpu.kernels.mission_v79_kernels import _sense_visible_v249
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67, compute_channel_gain_v67_np
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    positions = np.array([[[124.,125.,100.], [75.,125.,100.]]],dtype=np.float32)
    b75 = np.array([[119.,125.,2.,-5.]], dtype=np.float32)
    b110 = np.column_stack((b75, np.array([110],dtype=np.float32)))
    payloads = [wp.array(br,dtype=wp.float32,device="cpu") for br in (b75,b110)]
    pdev = wp.array(positions,dtype=wp.float32,device="cpu")
    alive = wp.array(np.ones((1,2),np.uint8),dtype=wp.uint8,device="cpu")
    bo = wp.zeros((0,2),dtype=wp.int32,device="cpu")
    gain = wp.zeros((1,2,2),dtype=wp.float32,device="cpu")
    for model_id, model in [(1,"multi_obstacle"),(3,"rooftop_knife_edge")]:
        trials = []
        for host, br in zip((b75,b110),payloads):
            wp.launch(compute_channel_gain_v67,(1,2),
                [pdev,alive,br,bo,gain,2,1,0,3,20,50.0,model_id,12.,0,0,0], device="cpu")
            ref=compute_channel_gain_v67_np(positions,host,[],3,20,50.,obstacle_model=model)
            np.testing.assert_allclose(gain.numpy(),ref,rtol=2e-4,atol=1e-14)
            trials.append(gain.numpy()[0,0,1])
        assert trials[1] < trials[0] * .1

    for br, expected_tick in zip(payloads,(1,-1)):
        w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(LEGACY,envs=1,device="cpu",seed=44))
        b, n = w.buffers, w.network
        p=b["positions"].numpy().copy()
        p[0,0]=positions[0,0]
        wp.copy(b["positions"],wp.array(p,dtype=wp.float32,device="cpu"))
        # Camera eligibility does not consult the RF map. Synthetic UAV and
        # target cell below are inside a 100m circular blackout at (75,125).
        zs=w.blackout_wp.numpy().copy()
        zs[0]=(1,2,100)
        wp.copy(w.blackout_wp,wp.array(zs,dtype=wp.int32,device="cpu"))
        w._observe()
        assert b["obs"].numpy()[0,0,5]==0.0
        cell=2*20+1
        wp.launch(_sense_visible_v249,(1,6),
            [n.state,b["positions"],b["truth"],b["episode_step"],b["episode_id"],
             b["battery"],b["unsafe_mask"],b["failed"],br,1,0,44,.9,.1,0.,1,0],device="cpu")
        assert n.data["ledger_gen"].numpy()[0,0,0,cell]==expected_tick


def test_production_tick_senses_legal_target_in_blackout_without_delivering_it():
    wp = pytest.importorskip("warp")
    from zhang_xue.environment.rect_geometry_v234 import rect_point_distance
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    w = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(LEGACY, envs=1, device="cpu", seed=44))
    b, n = w.buffers, w.network
    buildings = w.build_wp.numpy()
    c = next(int(c) for c in np.flatnonzero(b["truth"].numpy()[0]) if
             np.hypot((c % 20 + .5) * 50., (c // 20 + .5) * 50.) > 300.0 and
             min(rect_point_distance((c % 20 + .5) * 50., (c // 20 + .5) * 50., row)
                 for row in buildings) > 5.0)
    assert b["target_legal_mask"].numpy()[0,c] == 1
    ix, iy = c % 20, c // 20
    xy = ((ix + .5)*50., (iy + .5)*50.)

    def put(a, index, value):
        host = a.numpy().copy()
        host[index] = value
        wp.copy(a, wp.array(host, dtype=a.dtype, device="cpu"))

    original_launch = b["pos_xy"].numpy()[0,0].copy()
    put(w.blackout_wp, 0, (ix, iy, 100))
    put(b["positions"], (0,0,slice(0,2)), xy)
    put(b["pos_xy"], (0,0), xy)
    w._update_phy()
    w._observe()
    assert b["obs"].numpy()[0,0,5] == 0.0
    assert b["mask"].numpy()[0,0,1] == 0
    a = wp.zeros((1,6,2), dtype=wp.float32, device="cpu")
    d = wp.array(np.ones((1,6), np.int32), dtype=wp.int32, device="cpu")
    for tick in (1,2):
        w.step(a,d)
        assert b["failed"].numpy()[0] == 0
        assert n.data["ledger_gen"].numpy()[0,0,0,c] == tick
        assert n.data["gcs_latest"].numpy()[0,c] == -1

    # Reposition to the original clean launch site to isolate the
    # leave-zone protocol from policy navigation or building avoidance.
    put(b["positions"], (0,0,slice(0,2)), original_launch)
    put(b["pos_xy"], (0,0), original_launch)
    w._update_phy()
    w._observe()
    assert b["obs"].numpy()[0,0,5] == 1.0
    for _ in range(20):
        w.step(a,d)
        if n.data["gcs_latest"].numpy()[0,c] >= 0:
            break
    # The delivered sample was generated inside the outage, not at launch.
    assert n.data["gcs_latest"].numpy()[0,c] == 2
