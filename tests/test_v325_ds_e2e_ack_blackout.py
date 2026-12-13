"""V325: original hop ACK never equals DS application acknowledgement.

The real pinned UavNetSim has per-hop AckPacket, but knows nothing about
Dempster-Shafer ledger watermarks. In current project a GCS merge and a
subsequent source-side application ACK are separate events. Verify this with
current DSDV + 1/6/11, including a radio blackout after GCS merge.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67,_deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67


@wp.kernel
def _accept_data_at_gcs(s: NetworkBuffersV67,d:SimDimsV67,seq:int):
    # Only after successful radio transport; source ref corresponds to
    # Dsdv.packet_reception(DataPacket) at destination.
    _deliver_data_v67(s,d,0,d.gcs_id,0,0,0,seq)


@wp.kernel
def _receive_app_ack_at_uav(s: NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,0,d.gcs_id,seq)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_ds_e2e_ack_not_spoofed_by_source_hop_ack_or_blackout(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable until user provisions GPU")
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        device=device,routing_profile="dsdv",source_multichannel=True,
    )
    d=n.data
    # Genuine DS observation, packed DATA and per-destination in-flight snapshot.
    wp.to_torch(d["now"])[0]=1_000_000
    wp.to_torch(d["ledger_gen"])[0,0,0,1]=5
    wp.to_torch(d["ledger_pos"])[0,0,0,1]=512
    dest=wp.array(np.array([[2,-1]],dtype=np.int32),device=device,dtype=wp.int32)
    wp.launch(inject_v67,dim=(1,2),inputs=[n.state,n.dims,dest],device=device)
    assert int(d["pending_valid"].numpy()[0,0,1])==1
    seq=int(d["pending_seq"].numpy()[0,0,1])

    # Destination application *receives* DS data; this does not yet prove
    # that the sender heard the E2E application ACK.
    wp.launch(_accept_data_at_gcs,dim=1,inputs=[n.state,n.dims,seq],device=device)
    assert int(d["ledger_gen"].numpy()[0,2,0,1])==5
    assert int(d["stats_gcs"].numpy()[0])==1
    assert int(d["ack_origin_gen"].numpy()[0,0,2,1])<5
    assert int(d["pending_valid"].numpy()[0,0,1])==1

    # Complete RF blackout for all endpoints (gain=0); no over-the-air ACK
    # can be delivered despite the GCS's queued application response.
    n.set_channel_gain(np.zeros((1,3,3),np.float32))
    n.step(duration_us=100_000,max_events=4096,check_host_guards=True)
    assert int(d["ack_origin_gen"].numpy()[0,0,2,1])<5
    assert int(d["pending_valid"].numpy()[0,0,1])==1
    assert int(d["stats_e2e"].numpy()[0])==0

    # Explicitly simulate later, genuinely received application ACK.
    wp.launch(_receive_app_ack_at_uav,dim=1,inputs=[n.state,n.dims,seq],device=device)
    assert int(d["ack_origin_gen"].numpy()[0,0,2,1])==5
    assert int(d["pending_valid"].numpy()[0,0,1])==0
    assert int(d["stats_e2e"].numpy()[0])==1
    wp.launch(_receive_app_ack_at_uav,dim=1,inputs=[n.state,n.dims,seq],device=device)
    assert int(d["stats_e2e"].numpy()[0])==1
