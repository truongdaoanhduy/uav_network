import warp as wp
import numpy as np
from zhang_xue.gpu.kernels.phy_v67 import _in_blackout_v67

@wp.kernel
def probe(x:wp.array(dtype=wp.float32),b:wp.array2d(dtype=wp.int32),out:wp.array(dtype=wp.int32)):
    i=wp.tid()
    out[i]=_in_blackout_v67(x[i],25.0,20,50.0,b,1,0,0,0,0)

def test_grid_blackout_does_not_extrude_infinitely_beyond_aoi():
    x=wp.array(np.array([-1000.,-0.01,0.,49.99,50.0],np.float32),device='cpu')
    b=wp.array(np.array([[0,0]],np.int32),device='cpu')
    out=wp.zeros(5,dtype=wp.int32,device='cpu')
    wp.launch(probe,5,inputs=[x,b,out],device='cpu')
    assert out.numpy().tolist()==[0,0,1,1,0]
