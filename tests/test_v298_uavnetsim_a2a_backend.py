"""V298 optional UavNetSim-v1 A2A GPU backend contract and original-source parity.

An original upstream checkout is REQUIRED for this parity test; no mock oracle.
Set UAVNETSIM_UPSTREAM_SOURCE to pinned c2703f24... original source directory.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

ROOT = Path(__file__).resolve().parents[1]
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
YAML = ROOT / "research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml"


@pytest.mark.parametrize("cw,capture,valid", [
    (1, False, False), (0, False, False), (1, True, False), (0, True, True),
])
def test_backend_requires_explicit_upstream_mac_contract(cw, capture, valid):
    p = GPUWorldV80Params(obstacle_model="uavnetsim_a2a",
                          cw_inclusive_upper=cw, enable_strongest_capture=capture)
    if valid:
        p.validate()
    else:
        with pytest.raises(ValueError, match="upstream CW"):
            p.validate()


def test_frozen_default_not_changed_and_optin_yaml_is_different():
    a = GPUWorldV80Params()
    assert a.obstacle_model == "multi_obstacle"
    assert a.cw_inclusive_upper == 1
    assert a.enable_strongest_capture is False
    p = GPUWorldV80Params.from_yaml(
        YAML, envs=2, device="cpu", seed=44,
        cw_inclusive_upper=0, enable_strongest_capture=True,
    )
    assert p.obstacle_model == "uavnetsim_a2a"
    assert p.queue_capacity == 64
    assert p.cw_inclusive_upper == 0
    assert p.enable_strongest_capture is True
    assert p.num_targets == 15 and p.num_buildings == 10


def test_cw_rejects_bool_and_non_binary():
    for value in (True, False, -1, 2, 0.0, 1.0):
        p = GPUWorldV80Params(cw_inclusive_upper=value)
        with pytest.raises(ValueError, match="cw_inclusive_upper"):
            p.validate()


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("distance", [2.0, 10.0, 80.0, 500.0, 1000.0])
def test_a2a_gain_matches_original_uavnetsim_path_gain(blocked, distance):
    path = os.environ.get("UAVNETSIM_UPSTREAM_SOURCE") or str(ROOT / "third_party/UavNetSim")
    if not (Path(path) / "phy/a2a.py").is_file():
        pytest.fail("Pinned UavNetSim missing; git submodule update --init third_party/UavNetSim")
    upstream = Path(path)
    got_sha = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    assert got_sha == PIN
    if blocked and distance <= 10.0:
        # Keep source, receiver and obstacle physically separated at short range.
        x0, x1 = -distance / 2, distance / 2
        building = (0.0, 0.0, distance / 10, -2.0, 110.0)
    else:
        x0, x1 = 0.0, distance
        building = (distance / 2, 0.0, min(8.0, distance / 10), -2.0, 110.0)
    pos = np.array([[[x0, 0, 50], [x1, 0, 50]]], dtype=np.float32)
    if not blocked:
        buildings = []
    else:
        buildings = [building]
    got = compute_channel_gain_v67_np(
        pos, buildings, [], 0, grid_w=20, cell_size_m=50.0,
        obstacle_model="uavnetsim_a2a",
    )
    code = (
        "import json,sys;sys.path.insert(0,sys.argv[1]);"
        "from phy.a2a import path_gain;"
        "from utils.config import CARRIER_FREQUENCY;"
        "print(json.dumps(path_gain(float(sys.argv[2]),CARRIER_FREQUENCY,"
        "'urban' if sys.argv[3]=='1' else 'free_space',sys.argv[3]=='0')))"
    )
    expected = float(subprocess.check_output(
        [sys.executable, "-c", code, str(upstream), str(distance),
         "1" if blocked else "0"], text=True).strip())
    assert float(got[0, 0, 1]) == pytest.approx(expected, rel=2e-5)
    assert got[0, 1, 0] == got[0, 0, 1]


def test_no_upstream_false_blackout_when_no_blackout_and_physics_is_symmetric():
    pos = np.array([[[0, 0, 50], [75, 0, 50], [0, 150, 50]]], dtype=np.float32)
    g = compute_channel_gain_v67_np(pos, [], [], 0, 20, 50.,
                                     obstacle_model="uavnetsim_a2a")
    assert np.all(g[0] >= 0)
    np.testing.assert_array_equal(g, g.transpose(0, 2, 1))
    assert np.all(np.diag(g[0]) == 0)

def test_real_cuda_a2a_kernel_matches_upstream_path_gain_and_cpu_reference():
    import warp as wp
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable; run this parity gate on GPU")
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
    from zhang_xue.environment.rect_geometry_v234 import segment_box_hit
    p = os.environ.get("UAVNETSIM_UPSTREAM_SOURCE") or str(ROOT / "third_party/UavNetSim")
    if not (Path(p) / "phy/a2a.py").is_file():
        pytest.fail("Pinned original source missing; initialize third_party/UavNetSim")
    assert subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"],
                                   text=True).strip() == PIN
    import importlib.util
    # Import actual original function through a child interpreter to avoid 'utils' collisions.
    src = (
        "import json,sys;sys.path.insert(0,sys.argv[1]);"
        "from phy.a2a import path_gain;"
        "from utils.config import CARRIER_FREQUENCY;"
        "print(json.dumps([path_gain(float(d),CARRIER_FREQUENCY,m,bool(l)) "
        "for (d,m,l) in json.loads(sys.argv[2])]))"
    )
    rng = np.random.default_rng(44)
    n = 32
    positions = np.zeros((n, 2, 3), np.float32)
    positions[:, :, 2] = 50.
    # Deterministic distance and blocked/unblocked geometry, orthogonal to blackout.
    distances = rng.uniform(20., 900., size=n)
    blocked = [i % 2 == 1 for i in range(n)]
    positions[:, 1, 0] = distances
    building = np.zeros((n, 5), np.float32)
    for i in range(n):
        building[i] = (float(distances[i] / 2), 0., 5., -5.,
                       110. if blocked[i] else 20.)
    assert all(segment_box_hit(positions[i,0], positions[i,1], building[i]) == blocked[i]
               for i in range(n))
    truth = json.loads(subprocess.check_output([
        sys.executable, "-c", src, p,
        json.dumps([(float(d), "urban" if b else "free_space", 0 if b else 1)
                    for d,b in zip(distances,blocked)]),
    ], text=True))
    device = "cuda:0"
    gain = wp.zeros((n,2,2),dtype=wp.float32,device=device)
    wp.launch(
        compute_channel_gain_v67,dim=(n,2),device=device,
        inputs=[
            wp.array(positions,dtype=wp.float32,device=device),
            wp.array(np.ones((n,2),np.uint8),dtype=wp.uint8,device=device),
            wp.array(building,dtype=wp.float32,device=device),
            wp.array(np.zeros((n,3),np.int32),dtype=wp.int32,device=device),
            gain, 2, 1, 0, 0, 20, 50., 4, 999., 1, 0, 2,
        ],
    )
    actual = gain.numpy()[:,0,1]
    np.testing.assert_allclose(actual, np.asarray(truth), rtol=4e-5, atol=0.)
    np.testing.assert_array_equal(gain.numpy()[:,0,1],gain.numpy()[:,1,0])


def test_original_uavnetsim_airspace_los_matches_flat_rectangle_geometry():
    """Actual upstream Airspace (Shapely geometry) vs Warp's geometric oracle.

    Scope is exactly 1 rectangular building on flat terrain, not arbitrary OSM meshes.
    """
    path = os.environ.get('UAVNETSIM_UPSTREAM_SOURCE') or str(ROOT / 'third_party/UavNetSim')
    if not (Path(path) / 'scene/airspace.py').is_file():
        pytest.fail('Pinned original source missing; initialize third_party/UavNetSim')
    upstream = Path(path)
    assert subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],
                                   text=True).strip() == PIN
    code = r'''
import json,random,sys
sys.path.insert(0,sys.argv[1])
from scene.models import SceneModel
from scene.airspace import Airspace
from zhang_xue.environment.rect_geometry_v234 import segment_box_hit
model=SceneModel.model_validate({
 "schema_version":1,"name":"V298 rectangle LOS oracle",
 "anchor":{"latitude":0,"longitude":0},"size_x":1000.,"size_y":1000.,
 "features":[{
  "id":"building0","category":"building","height":110.,
  "material":"itu_concrete","source":"V298",
  "footprint":[{"x":490,"y":490},{"x":510,"y":490},
               {"x":510,"y":510},{"x":490,"y":510}]
 }]
})
air=Airspace(model,max_height=300.,building_clearance=0.,boundary_clearance=0.,
             min_flight_height=0.,max_flight_height=300.)
random.seed(44)
pairs=[]
for i in range(200):
 a=(random.uniform(350,475),random.uniform(470,530),50. if i%2==0 else 150.)
 b=(random.uniform(525,650),random.uniform(470,530),a[2])
 pairs.append((a,b))
for i in range(200):
 pairs.append(((random.uniform(0,1000),random.uniform(0,1000),random.uniform(0,250)),
               (random.uniform(0,1000),random.uniform(0,1000),random.uniform(0,250))))
mismatches=0
upstream_los=0
gpu_los=0
for a,b in pairs:
 x=air.has_line_of_sight(a,b)
 y=not segment_box_hit(a,b,(500.,500.,10.,-10.,110.))
 upstream_los+=bool(x);gpu_los+=bool(y)
 mismatches+=(x!=y)
print(json.dumps({"pairs":len(pairs),"mismatches":mismatches,
                  "original_los_count":upstream_los,"warp_geometry_los_count":gpu_los}))
'''
    proc = subprocess.check_output(
        [sys.executable, '-c', code, str(upstream)],
        text=True, env={**os.environ,
                        'PYTHONPATH': str(ROOT / 'research/zhang_xue/src')},
    )
    result = json.loads(proc)
    assert result['pairs'] == 400
    assert 0 < result['original_los_count'] < 400
    assert result['mismatches'] == 0
