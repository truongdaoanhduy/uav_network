"""V308 PDR Warp CPU/CUDA: per-source isolation, duplicates, overflow, reset, legacy."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, PKT_TTL_US, PDR_RING_V308
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251,pdr_receive_v251


@wp.kernel
def _v308_batch_two_gcs_each_source(s:NetworkBuffersV67,n_uav:int):
    e=wp.tid()
    for src in range(n_uav):
        # Both seq values map to the same seq%128, but dedicated offer_idx must not.
        a=src*3+1
        b=a+128
        pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,src,a,PKT_TTL_US)
        pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,src,b,PKT_TTL_US+500_000)
        s.now[e]=600_000
        pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,src,b,PKT_TTL_US+500_000)
        pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,src,a,PKT_TTL_US)
        pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,src,b,PKT_TTL_US+500_000)


@wp.kernel
def _v308_batch_overflow(s:NetworkBuffersV67):
    e=wp.tid()
    for seq in range(PDR_RING_V308+1):
        # All 129 offers live at ~6.4s, 50ms spacing.
        pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,seq+1,PKT_TTL_US+seq*50_000)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("envs", [1,256])
def test_v308_real_warp_parallel_gcs_offer_and_receive(device,envs):
    if device!="cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    net=WarpCompressedRadioNetworkV67(envs,num_uavs=6,grid_w=2,q_cap=8,device=device,pdr_cohort_v308_optin=True)
    assert np.all(net.data["pdr_cohort_v308_enabled"].numpy()==1)
    wp.launch(_v308_batch_two_gcs_each_source,dim=envs,inputs=[net.state,6],device=device)
    assert np.all(net.data["pdr_gcs_offered"].numpy()==12)
    assert np.all(net.data["pdr_gcs_received"].numpy()==12)
    assert not net.data["pdr_invalid"].numpy().any()
    assert np.all(net.data["pdr_offer_idx"].numpy()==2)
    net.reset()
    assert np.all(net.data["pdr_cohort_v308_enabled"].numpy()==1)
    assert not net.data["pdr_gcs_offered"].numpy().any()
    assert not net.data["pdr_offer_idx"].numpy().any()


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_v308_real_warp_fail_closed_129_live_offers(device):
    if device!="cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    net=WarpCompressedRadioNetworkV67(4,num_uavs=2,grid_w=2,q_cap=8,device=device,pdr_cohort_v308_optin=True)
    wp.launch(_v308_batch_overflow,dim=4,inputs=[net.state],device=device)
    assert np.all(net.data["pdr_invalid"].numpy()[:,0] == 1)
    assert np.all(net.data["pdr_invalid"].numpy()[:,1] == 0)
    assert np.all(net.data["pdr_gcs_offered"].numpy()==129)


def test_v308_flag_strict_bool_and_default_legacy():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2)
    assert int(net.data["pdr_cohort_v308_enabled"].numpy()[0]) == 0
    with pytest.raises(ValueError, match="pdr_cohort_v308_optin"):
        WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,pdr_cohort_v308_optin=1)
