"""Separate application offers from MAC admissions; avoid phantom live cohorts."""
import numpy as np
import warp as wp
import pytest
from zhang_xue.gpu.kernels.pdr_v251 import pdr_receive_v251
from zhang_xue.gpu.state_v67 import NetworkBuffersV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


@pytest.mark.parametrize("v308",[False,True])
def test_full_queue_is_not_an_accepted_pdr_cohort_and_does_not_invalidate_ring(v308):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=4,grid_w=2,q_cap=1,device='cpu',
        routing_profile="legacy")
    net.dims.enable_pdr_audit=1
    s=net.data
    if v308:s["pdr_cohort_v308_enabled"].fill_(1)
    gen=s['ledger_gen'].numpy()
    gen[0,0,0,0]=0
    gen[0,2,2,0]=0
    wp.copy(s['ledger_gen'],wp.array(gen,dtype=wp.int16,device='cpu'))
    q=s['q_count'].numpy()
    q[0,2]=1 # full queue; source 2 cannot enqueue any DATA
    wp.copy(s['q_count'],wp.array(q,dtype=wp.uint8,device='cpu'))
    dest=wp.array(np.array([[4,-1,4,-1]],dtype=np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,4),inputs=[net.state,net.dims,dest],device='cpu')
    assert int(s['pdr_gcs_offered'].numpy()[0])==2
    assert int(s['pdr_gcs_admitted'].numpy()[0])==1
    repeat=wp.array(np.array([[-1,-1,4,-1]],dtype=np.int32),dtype=wp.int32,device='cpu')
    for _ in range(3):
        wp.launch(inject_v67,dim=(1,4),inputs=[net.state,net.dims,repeat],device='cpu')
    # Keep the offered denominator (queue-full losses count towards PDR).
    assert int(s['pdr_gcs_offered'].numpy()[0])==5
    assert int(s['pdr_gcs_admitted'].numpy()[0])==1
    assert int(s['pdr_offer_idx'].numpy()[0,2])==0
    assert np.all(s['pdr_seq'].numpy()[0,2,:]==0)
    assert np.all(s['pdr_seq_v308'].numpy()[0,2,:]==0)
    assert int(s['pdr_invalid'].numpy()[0,2])==0


@wp.kernel
def _pdr_deliver_admitted_probe(s: NetworkBuffersV67):
    # Source 0 was admitted to the MAC; source 2 was rejected.
    seq = s.q_seq[0,0,0]
    expiry = s.q_expiry[0,0,0]
    pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,0,0,seq,expiry)


@pytest.mark.parametrize("v308",[False,True])
def test_full_queue_pdr_delivers_admitted_only(v308):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=4,grid_w=2,q_cap=1,device='cpu',routing_profile='legacy')
    net.dims.enable_pdr_audit=1
    s=net.data
    if v308:s['pdr_cohort_v308_enabled'].fill_(1)
    ledger=s['ledger_gen'].numpy()
    ledger[0,0,0,0]=0
    ledger[0,2,2,0]=0
    wp.copy(s['ledger_gen'],wp.array(ledger,dtype=wp.int16,device='cpu'))
    q=s['q_count'].numpy();q[0,2]=1
    wp.copy(s['q_count'],wp.array(q,dtype=wp.uint8,device='cpu'))
    dest=wp.array(np.array([[4,-1,4,-1]],np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,4),inputs=[net.state,net.dims,dest],device='cpu')
    wp.launch(_pdr_deliver_admitted_probe,dim=1,inputs=[net.state],device='cpu')
    assert int(s['pdr_gcs_offered'].numpy()[0]) == 2
    assert int(s['pdr_gcs_admitted'].numpy()[0]) == 1
    assert int(s['pdr_gcs_received'].numpy()[0]) == 1
    assert not s['pdr_invalid'].numpy().any()
