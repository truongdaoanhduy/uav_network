"""Long grazing rays and rounded margins in 3D."""
import math
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.segment_geometry_v388 import _segment_hits_cylinder_3d_v79
from zhang_xue.environment.rect_geometry_v234 import segment_box_hit

@wp.kernel
def grazing(out:wp.array(dtype=wp.int32)):
    i=wp.tid()
    eps=.0001+float(i)*.0001
    out[i]=_segment_hits_cylinder_3d_v79(-200.,-200.,50.,1200.,1200.,50.,
        500.,500.+(20.+eps)*1.41421356237,20.,100.)


def test_fp32_cylinder_does_not_hit_outside_grazing_rays():
    out=wp.zeros(1000,dtype=wp.int32,device='cpu')
    wp.launch(grazing,1000,[out],device='cpu')
    assert np.count_nonzero(out.numpy())==0


def test_3d_rectangle_rounds_xy_corners_after_vertical_clipping():
    b=(100.,100.,10.,-10.,75.)
    assert not segment_box_hit((111.5,111.5,50.),(111.5,111.5,50.),b,2.)
    assert segment_box_hit((111.,111.,50.),(111.,111.,50.),b,2.)
    # XY enters the shape only after the segment has passed above the roof.
    assert not segment_box_hit((120.,100.,74.),(100.,100.,80.),b,2.)
    assert not segment_box_hit((100.,100.,76.),(100.,100.,90.),b,2.)
