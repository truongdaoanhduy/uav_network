"""V325 active scene: original UavNetSim Airspace A2A vs Warp CPU/GPU.

Precisely delimit what is source-derived (building polygon 3D LoS, A2A gain)
and what is a project-only policy (binary blackout regions and static GCS).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67, compute_channel_gain_v67_np

UP = Path(__file__).resolve().parents[1] / "third_party" / "UavNetSim"
sys.path.insert(0, str(UP))
from scene.models import SceneModel, GeoAnchor, SceneFeature, EnuPoint
from scene.airspace import Airspace
from phy.a2a import path_gain
from utils import config


def _fixture():
    # 10 rectangles of the actual science model; each (cx,cy,hw,-hh,roof).
    rects = np.array([
        (500,500,80,-80,110),(300,550,65,-40,110),
        (600,380,50,-60,110),(770,770,65,-65,110),
        (350,250,45,-35,110),(120,450,60,-45,110),
        (800,160,40,-40,110),(620,850,50,-40,110),
        (450,680,55,-50,110),(810,520,40,-55,110),
    ], dtype=np.float32)
    blackouts = np.array([
        # Original project circle_m: center ((cell_x+.5)*50, (cell_y+.5)*50).
        (10,10,100),(4,16,110),(15,3,130),
    ], dtype=np.int32)
    positions = np.array([[
        (120,80,50),(650,650,50),(520,530,50),
        (400,180,50),(225,825,50),(850,350,50),
        (0,0,1.5),  # GCS logical z0; this is radio antenna trial z1.5.
    ]], dtype=np.float32)
    features = []
    for k, (cx,cy,hw,neg_hh,zroof) in enumerate(rects):
        hh=-neg_hh
        features.append(SceneFeature(
            id=f"B{k}",category="building",
            footprint=[
                EnuPoint(x=float(cx-hw),y=float(cy-hh)),
                EnuPoint(x=float(cx+hw),y=float(cy-hh)),
                EnuPoint(x=float(cx+hw),y=float(cy+hh)),
                EnuPoint(x=float(cx-hw),y=float(cy+hh)),
            ],
            height=float(zroof),
        ))
    scene = SceneModel(
        name="V325 10 rectangles flat terrain",
        anchor=GeoAnchor(latitude=0.,longitude=0.),
        size_x=1000.,size_y=1000.,features=features,
    )
    a=Airspace(scene, max_height=200.)
    return positions,rects,blackouts,a


def _is_blackout(pos, blackouts):
    x,y=float(pos[0]),float(pos[1])
    for cx,cy,r in blackouts:
        dx=x-(int(cx)+.5)*50.
        dy=y-(int(cy)+.5)*50.
        if dx*dx+dy*dy<=int(r)*int(r):
            return True
    return False


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_scene_building_blackout_overlap_gcs_a2a_original_and_warp(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("GPU not available on Sandbox; deferred CUDA validation")
    points,rectangles,blackouts,airspace = _fixture()
    assert airspace.terrain is None
    assert _is_blackout(points[0,2],blackouts)
    assert _is_blackout(points[0,4],blackouts)
    assert airspace.building_at(points[0,2]) is not None  # real blackout/building overlap
    assert not _is_blackout(points[0,6],blackouts)
    assert float(points[0,6,2])==1.5
    pure_cpu=compute_channel_gain_v67_np(
        points,rectangles,blackouts,0,grid_w=20,cell_size_m=50.,
        obstacle_model="uavnetsim_a2a",blackout_shape="circle_m",
    )
    p=wp.array(points,device=device)
    g=wp.zeros((1,7,7),dtype=wp.float32,device=device)
    wp.launch(compute_channel_gain_v67,dim=(1,7), inputs=[
        p,wp.array(np.ones((1,7),dtype=np.uint8),device=device),
        wp.array(rectangles,device=device),wp.array(blackouts,device=device),
        g,7,10,3,0,20,50.,4,12.,0,3,2,
    ],device=device)
    actual=g.numpy()
    np.testing.assert_allclose(actual,pure_cpu,rtol=3e-6,atol=0)
    assert np.array_equal(np.diagonal(actual[0]),np.zeros(7))
    assert np.array_equal(actual[0],actual[0].T)
    source_los=source_nlos=blackout_zero=0
    for i in range(7):
        for j in range(i+1,7):
            a,b=points[0,i],points[0,j]
            blocked=_is_blackout(a,blackouts) or _is_blackout(b,blackouts)
            if blocked:
                expected=0.
                blackout_zero+=1
            else:
                los=airspace.has_line_of_sight(a,b)
                distance=max(1.,math.dist(a,b))
                expected=path_gain(distance,config.CARRIER_FREQUENCY,
                                   config.LOS_A2A_MODEL if los else config.NLOS_A2A_MODEL,los)
                source_los+=int(los)
                source_nlos+=int(not los)
            assert float(actual[0,i,j])==pytest.approx(expected,rel=4e-6,abs=0.),\
                (i,j,blocked,expected,float(actual[0,i,j]))
    assert blackout_zero>=6
    assert source_los>=1
    assert source_nlos>=1
    assert not _is_blackout(points[0,0],blackouts)
    assert actual[0,0,6]>0.0  # GCS nonblackout link has source A2A gain
