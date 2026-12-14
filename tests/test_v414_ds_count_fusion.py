"""Preserve strong finite evidence and jointly discount origin BPAs."""
import math
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404
from zhang_xue.belief.dempster_shafer import fuse_provenance_counts, counts_to_canonical_ds_stable


@wp.kernel
def fuse(s: NetworkBuffersV67, out: wp.array2d(dtype=wp.float32), mode: int):
    m = _fuse_uq88_fp32_v404(s, 0, 6, 0, 0, -1.6094379124341003, 1., 1, mode)
    for k in range(3):out[0, k] = m[k]


def warp_fusion(p, n, ages, mode):
    net = WarpCompressedRadioNetworkV67(1, num_uavs=6, device='cpu')
    for org, (pos, neg, age) in enumerate(zip(p, n, ages)):
        wp.to_torch(net.data['ledger_gen'])[0, 6, org, 0] = 0
        wp.to_torch(net.data['ledger_pos'])[0, 6, org, 0] = pos
        wp.to_torch(net.data['ledger_neg'])[0, 6, org, 0] = neg
        wp.to_torch(net.data['ledger_rx_age_s'])[0, 6, org, 0] = age
    out = wp.zeros((1, 3), dtype=wp.float32, device='cpu')
    wp.launch(fuse, 1, [net.state, out, mode], device='cpu')
    return out.numpy()[0]


@pytest.mark.parametrize('count', [18, 120, 500])
def test_finite_opposite_counts_remain_balanced_before_and_after_fp32_underflow(count):
    expected = [.5, .5, 0.]
    np.testing.assert_allclose(warp_fusion([count, 0], [0, count], [0., 0.], 0), expected, atol=1e-6)
    got = fuse_provenance_counts([count, 0], [0, count], [0, 0], [0., 0.], eta=1., mode='sum')
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_one_origin_max_uses_joint_bpa_discount_and_cpu_gpu_agree():
    base = np.array(counts_to_canonical_ds_stable(4, 3, .8, .8))
    expected = base * math.exp(-1.)
    expected[2] = 1. - expected[0] - expected[1]
    np.testing.assert_allclose(warp_fusion([4], [3], [1.], 1), expected, atol=2e-6)
    got = fuse_provenance_counts([4], [3], [0], [1.], eta=1., mode='zhang_max')
    np.testing.assert_allclose(got, expected, atol=2e-6)

from zhang_xue.gpu.kernels.mission_v79_fusion_v395 import _fuse_uq88_v364

@wp.kernel
def varied_fusion(s:NetworkBuffersV67,out:wp.array2d(dtype=wp.float32),mode:int,
                  lmf:wp.float64,lme:wp.float64):
    e=wp.tid()
    m=_fuse_uq88_v364(s,e,6,0,0,lmf,lme,1.,1,mode)
    for k in range(3):out[e,k]=m[k]

@pytest.mark.parametrize('mf,me',[(.8,.8),(.7,.4),(0.,.8)])
@pytest.mark.parametrize('mode',[0,1])
def test_random_mixed_origin_discount_parity_through_u16_count_limit(mf,me,mode):
    rng=np.random.default_rng(414)
    count=48
    p=rng.integers(0,65536,(count,6),dtype=np.uint16)
    n=rng.integers(0,65536,(count,6),dtype=np.uint16)
    p[0]=[65535,0,0,0,0,0];n[0]=[0,65535,0,0,0,0]
    ages=rng.choice([0.,.001,.5,1.,20.,80.],(count,6)).astype(np.float32)
    ages[0]=0.
    net=WarpCompressedRadioNetworkV67(count,num_uavs=6,device='cpu')
    lp=net.data['ledger_pos'].numpy();ln=net.data['ledger_neg'].numpy()
    lt=net.data['ledger_gen'].numpy();la=net.data['ledger_rx_age_s'].numpy()
    lp[:,6,:,0]=p;ln[:,6,:,0]=n;lt[:,6,:,0]=0;la[:,6,:,0]=ages
    for key,value in [('ledger_pos',lp),('ledger_neg',ln),('ledger_gen',lt),('ledger_rx_age_s',la)]:
        net.data[key].assign(value)
    out=wp.zeros((count,3),dtype=wp.float32,device='cpu')
    wp.launch(varied_fusion,count,[net.state,out,mode,math.log1p(-mf),math.log1p(-me)],device='cpu')
    expected=[fuse_provenance_counts(x,y,[0]*6,a,mf=mf,me=me,eta=1.,
        mode='sum' if mode==0 else 'zhang_max') for x,y,a in zip(p,n,ages)]
    np.testing.assert_allclose(out.numpy(),expected,atol=1e-5,rtol=1e-5)
