"""V326 RED/GREEN: E2E ACK is an application-level pending confirmation.

The source UavNetSim DSDV AckPacket only confirms a hop and has no DS E2E
contract; the mission's extra ACK must never increment a success metric
unless it identifies a live immutable pending snapshot for this destination.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67


@wp.kernel
def _fake_or_valid_e2e_ack(s:NetworkBuffersV67,d:SimDimsV67,rx:int,src:int,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,rx,src,seq)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_unmatched_wrong_destination_and_duplicate_ack_are_not_success(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA validation deferred")
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        device=device,routing_profile="dsdv",source_multichannel=True,
    )
    s=net.data
    wp.to_torch(s["now"])[0]=1_000_000
    wp.to_torch(s["ledger_gen"])[0,0,0,1]=7
    wp.to_torch(s["ledger_pos"])[0,0,0,1]=128
    dest=wp.array(np.array([[2,-1]],np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dest],device=device)
    assert int(s["pending_valid"].numpy()[0,0,1])==1
    seq=int(s["pending_seq"].numpy()[0,0,1])
    assert seq>0
    for rx,src,ack in [(0,2,seq+777),(0,1,seq),(2,0,seq),(1,2,seq)]:
        wp.launch(_fake_or_valid_e2e_ack,dim=1,inputs=[net.state,net.dims,rx,src,ack],device=device)
        assert int(s["stats_e2e"].numpy()[0])==0, (rx,src,ack)
        assert int(s["pending_valid"].numpy()[0,0,1])==1
        assert int(s["ack_origin_gen"].numpy()[0,0,2,1])<7

    # 64 adversarial ACKs must not poison the duplicate set or fool
    # the application metric before the valid ACK arrives.
    rng=np.random.default_rng(326)
    for fake_seq in rng.integers(seq+1,seq+1_000_000,size=64):
        wp.launch(_fake_or_valid_e2e_ack,dim=1,inputs=[net.state,net.dims,0,2,int(fake_seq)],device=device)
    assert int(s["stats_e2e"].numpy()[0])==0
    assert int(s["pending_valid"].numpy()[0,0,1])==1
    wp.launch(_fake_or_valid_e2e_ack,dim=1,inputs=[net.state,net.dims,0,2,seq],device=device)
    assert int(s["pending_valid"].numpy()[0,0,1])==0
    assert int(s["stats_e2e"].numpy()[0])==1
    assert int(s["ack_origin_gen"].numpy()[0,0,2,1])==7
    wp.launch(_fake_or_valid_e2e_ack,dim=1,inputs=[net.state,net.dims,0,2,seq],device=device)
    assert int(s["stats_e2e"].numpy()[0])==1
