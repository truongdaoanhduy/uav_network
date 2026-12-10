import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.mission_v96_backup import _vc_max_disc_v96

@wp.kernel
def limit(s:float,a:float,dt:float,out:wp.array(dtype=wp.float32)):
    out[0]=_vc_max_disc_v96(s,a,dt)

@pytest.mark.parametrize('s',[1.,3.,6.,10.,11.,100.,10000.])
def test_braking_limit_accounts_for_every_remaining_step(s):
    out=wp.zeros(1,dtype=wp.float32,device='cpu')
    wp.launch(limit,dim=1,inputs=[s,1.,1.,out],device='cpu')
    v=float(out.numpy()[0]);terms=np.maximum(v-np.arange(int(np.ceil(v))+1),0)
    assert terms.sum()==pytest.approx(s,rel=2e-6,abs=2e-6)
