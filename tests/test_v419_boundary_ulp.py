"""Regression against false building hits from rounded FP32 edge coordinates."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.rect_geometry_v234 import (
    _segment_hits_rect_xy_v234,_segment_hits_rect3d_height_v251)
from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306

@wp.kernel
def intersections(rows:wp.array2d(dtype=wp.float32),out:wp.array2d(dtype=wp.int32)):
    i=wp.tid()
    x0=rows[i,0];y0=rows[i,1];x1=rows[i,2];y1=rows[i,3]
    cx=rows[i,4];cy=rows[i,5];hx=rows[i,6];hy=rows[i,7]
    out[i,0]=_segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hx,hy)
    out[i,1]=_segment_hits_rect3d_height_v251(x0,y0,50.0,x1,y1,50.0,cx,cy,hx,hy,110.0)

def check_device(device):
    if device.startswith("cuda") and not wp.is_cuda_available():pytest.skip("requires CUDA")

def example_rows():
    cx=np.float32(595.97216796875);hx=np.float32(46.47482681274414)
    x=np.float32(cx+hx)
    assert float(x)>float(cx)+float(hx)  # independent float64 edge oracle
    return np.array([[x,500,x+10,500,cx,500,hx,30],
        [x,500,x,510,cx,500,hx,30],
        [x,500,cx-hx-10,500,cx,500,hx,30]],np.float32)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_rounded_edge_outward_tangent_and_inward_2d_3d(device):
    check_device(device);rows=example_rows()
    out=wp.zeros((3,2),dtype=wp.int32,device=device)
    wp.launch(intersections,3,[wp.array(rows,device=device),out],device=device)
    np.testing.assert_array_equal(out.numpy(),[[0,0],[0,0],[1,1]])

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("ray,expected",[(0,0),(1,0),(2,1)])
def test_real_no_shield_penalty_uses_consistent_edge_geometry(device,ray,expected):
    check_device(device);row=example_rows()[ray]
    prev=np.zeros((1,6,2),np.float32);prev[0,0]=row[:2]
    pos=np.zeros((1,6,3),np.float32);pos[0,0,:2]=row[2:4]
    bat=np.array([[1000.,0,0,0,0,0]],np.float32)
    reward=wp.zeros(1,dtype=wp.float32,device=device)
    counts=wp.zeros((1,3),dtype=wp.int32,device=device)
    wp.launch(_extra_swept_penalty_v306,1,[
        wp.array(pos,device=device),wp.array(prev,device=device),wp.array(bat,device=device),
        wp.array(np.array([[row[4],row[5],row[6],-row[7]]],np.float32),device=device),
        1,0,50.,reward,wp.zeros((1,8),dtype=wp.float32,device=device),
        wp.zeros(1,dtype=wp.uint8,device=device),counts,
        wp.zeros(1,dtype=wp.uint8,device=device),20.],device=device)
    assert int(counts.numpy()[0,0])==expected
    assert float(reward.numpy()[0])==-20.*expected

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_synthetic_all_faces_have_no_outward_or_tangent_false_hits(device):
    check_device(device);rng=np.random.default_rng(44);rows=[]
    for cx,cy,hx,hy in np.column_stack((rng.uniform(100,900,(1024,2)),
                                       rng.uniform(10,60,(1024,2)))).astype(np.float32):
        for axis in (0,1):
            c,h=(cx,hx) if axis==0 else (cy,hy)
            for sign in (-1,1):
                edge=np.float32(c+sign*h)
                if not (np.abs(np.float32(edge-c))>h and
                        abs(float(edge)-float(c))>float(h)):continue
                start=np.array([cx,cy],np.float32);start[axis]=edge
                for tangent in (False,True):
                    end=start.copy();end[1-axis if tangent else axis]+=10 if tangent else sign*10
                    rows.append([*start,*end,cx,cy,hx,hy])
    assert len(rows)>1000
    out=wp.zeros((len(rows),2),dtype=wp.int32,device=device)
    wp.launch(intersections,len(rows),[wp.array(np.array(rows,np.float32),device=device),out],device=device)
    assert not out.numpy().any(),f"false 2D/3D hits: {np.count_nonzero(out.numpy())}"
