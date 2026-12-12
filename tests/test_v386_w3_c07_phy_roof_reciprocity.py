"""W3-C07: one physical roof channel must be reciprocal under reverse endpoint order."""
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67


def test_exact_roof_tangent_link_gain_reciprocity_fp32():
    # Minimized concrete counterexample from 2048-world seeded adversarial probe.
    p=np.array([[[542.8628540039062,470.8271789550781,68.2457046508789],
                 [432.304931640625,473.7762145996094,68.2457046508789]]],dtype=np.float32)
    b=np.array([[469.9657287597656,472.2839660644531,19.28281593322754,
                 -46.680625915527344,136.4914093017578]],dtype=np.float32)
    g=wp.zeros((1,2,2),dtype=wp.float32,device='cpu')
    alive=wp.array(np.ones((1,2),dtype=np.uint8),dtype=wp.uint8,device='cpu')
    black=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(1,2),inputs=[wp.array(p,dtype=wp.float32,device='cpu'),alive,
        wp.array(b,dtype=wp.float32,device='cpu'),black,g,2,1,0,0,20,50.,3,12.,1,0,2],device='cpu')
    observed=g.numpy()[0]
    assert observed[0,1]>0 and observed[1,0]>0
    assert observed[0,1]==observed[1,0],observed.tolist()
