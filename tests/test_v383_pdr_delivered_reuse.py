import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,PKT_TTL_US,PDR_RING_V308
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251,pdr_receive_v251

@wp.kernel
def wrap(s:NetworkBuffersV67,delivered:int):
    e=wp.tid()
    for i in range(PDR_RING_V308+1):
        expiry=PKT_TTL_US+i
        s.now[e]=i
        pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,i+1,expiry)
        if delivered!=0:pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,i+1,expiry)

@pytest.mark.parametrize('delivered',[0,1])
def test_ring_reuse_invalidates_only_overwritten_live_unreceived_packets(delivered):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cpu',pdr_cohort_v308_optin=True)
    wp.launch(wrap,dim=1,inputs=[n.state,delivered],device='cpu')
    assert int(n.data['pdr_invalid'].numpy()[0,0])==(0 if delivered else 1)
    assert int(n.data['pdr_gcs_offered'].numpy()[0])==PDR_RING_V308+1
    assert int(n.data['pdr_gcs_received'].numpy()[0])==(PDR_RING_V308+1 if delivered else 0)
