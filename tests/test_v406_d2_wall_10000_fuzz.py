"""Property regression: 10,000 randomized wall/edge contacts on CPU/CUDA."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_wall_motion_v400 import _wall_contact_kinematics_v406
from zhang_xue.gpu.kernels.propulsion_energy_v393 import _zeng_accel_power_w_v393
from zhang_xue.mobility.rotary_energy import accel_full_step_reserve_v393_j

@wp.kernel
def probe_wall_energy(inputs:wp.array2d(dtype=wp.float32),
                      out:wp.array2d(dtype=wp.float32)):
    i=wp.tid()
    x0=inputs[i,0];y0=inputs[i,1]
    old_x=inputs[i,2];old_y=inputs[i,3]
    cx=inputs[i,4];cy=inputs[i,5]
    x_raw=x0+cx;y_raw=y0+cy
    nx=wp.clamp(x_raw,-200.,1200.)
    ny=wp.clamp(y_raw,-200.,1200.)
    stop_x=int(nx!=x_raw);stop_y=int(ny!=y_raw)
    v=_wall_contact_kinematics_v406(
        x0,y0,cx,cy,nx,ny,stop_x,stop_y,1.)
    old_eff_x=v[0] if stop_x!=0 and wp.abs(v[0])<=wp.abs(old_x) else old_x
    old_eff_y=v[1] if stop_y!=0 and wp.abs(v[1])<=wp.abs(old_y) else old_y
    power=_zeng_accel_power_w_v393(old_eff_x,old_eff_y,v[0],v[1],1.)
    out[i,0]=power+15.
    out[i,1]=wp.sqrt(v[0]*v[0]+v[1]*v[1])
    out[i,2]=wp.sqrt((v[0]-old_eff_x)*(v[0]-old_eff_x)+(v[1]-old_eff_y)*(v[1]-old_eff_y))
    out[i,3]=float(stop_x+stop_y)
    out[i,4]=v[2] if stop_x!=0 else v[2]-cx
    out[i,5]=v[3] if stop_y!=0 else v[3]-cy

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d2_02_10000_random_contact_propulsion_bounded(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    rng=np.random.default_rng(404406)
    n=10000
    v0=rng.normal(size=(n,2))
    v0=v0/np.linalg.norm(v0,axis=1,keepdims=True)*rng.uniform(0.,40.,size=(n,1))
    dv=rng.normal(size=(n,2))
    dv=dv/np.linalg.norm(dv,axis=1,keepdims=True)*rng.uniform(0.,8.,size=(n,1))
    v1=v0+dv
    v1=v1*np.minimum(1.,40./np.maximum(1e-6,np.linalg.norm(v1,axis=1,keepdims=True)))
    assert np.max(np.linalg.norm(v1-v0,axis=1))<=8.0001
    x=rng.choice(np.array([-200.,-199.,-195.,0.,500.,1195.,1199.,1200.]),size=n)
    y=rng.choice(np.array([-200.,-199.,-195.,0.,500.,1195.,1199.,1200.]),size=n)
    inp=np.column_stack((x,y,v0,v1)).astype(np.float32)
    src=wp.array(inp,dtype=wp.float32,device=device)
    dst=wp.zeros((n,6),dtype=wp.float32,device=device)
    wp.launch(probe_wall_energy,n,[src,dst],device=device)
    o=dst.numpy()
    max_reserve=accel_full_step_reserve_v393_j(40.,8.,1.,.1,radio_power_w=0.)
    assert np.all(np.isfinite(o))
    assert np.max(o[:,0])<=max_reserve+1e-3,(np.max(o[:,0]),max_reserve)
    assert np.max(o[:,1])<=40.0001
    assert np.max(o[:,2])<=8.0001,np.max(o[:,2])
    assert np.max(np.abs(o[:,4:6]))<=1e-5
    assert np.count_nonzero(o[:,3])>=500
