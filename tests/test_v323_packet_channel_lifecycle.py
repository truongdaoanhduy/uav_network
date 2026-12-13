"""V323 original UavNetSim packet channel lifecycle: generated DATA, relayed DATA, HELLO, ACK."""
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,PKT_TTL_US,DSDV_CTRL_CAP
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue

@wp.kernel
def check_v323_channel_ownership(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    # Source Drone.generate_data_packet/channel_assigner chooses channel once.
    src_slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,500,0,2,7,PKT_TTL_US,wp.uint32(1),0,1)
    data_ch=int(s.q_expiry[e,0,src_slot + 2*d.q_cap])
    # Source relay copy.copy(packet): receiver copies channel unchanged.
    relay_slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,1,PKT_DATA,500,0,2,7,PKT_TTL_US,wp.uint32(3),1,1)
    s.q_expiry[e,1,relay_slot + 2*d.q_cap]=s.q_expiry[e,0,src_slot + 2*d.q_cap]
    # Pinned Dsdv.broadcast_hello_packet gets fresh channel each generation.
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,0,-901,0)
    control_slot=int(s.dsdv_ctrl_head[e,0])
    hello_ch=int(s.dsdv_ctrl_ids[e,0,control_slot+DSDV_CTRL_CAP])
    # Received triggered DSDV HELLO rebuilds a new packet, so new channel draw.
    _v315_ctrl_enqueue(s.dsdv_control_enqueued,s.dsdv_control_lost,s.dsdv_ctrl_arrival,s.dsdv_ctrl_count,s.dsdv_ctrl_head,s.dsdv_ctrl_ids,s.hello_pending,s.hello_rng,s.overflow,s.route_seq,s.stats_control_generated_v312,s.tx_arrival_next,d,e,1,902,0)
    forwarded_ch=int(s.dsdv_ctrl_ids[e,1,int(s.dsdv_ctrl_head[e,1])+DSDV_CTRL_CAP])
    s.dsdv_purge_due[e,0 + 2*d.n_radio]=wp.int32(data_ch)
    s.dsdv_purge_due[e,1 + 3*d.n_radio]=s.dsdv_purge_due[e,0 + 2*d.n_radio]
    out[e,0]=data_ch
    out[e,1]=int(s.q_expiry[e,1,relay_slot + 2*d.q_cap])
    out[e,2]=hello_ch
    out[e,3]=forwarded_ch
    out[e,4]=int(s.dsdv_purge_due[e,1 + 3*d.n_radio])

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_v323_source_packet_channel_lifecycle(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(32,num_uavs=2,grid_w=2,q_cap=8,device=device,seed=44,
                          routing_profile='dsdv',source_multichannel=True)
    out=wp.zeros((32,5),device=device,dtype=wp.int32)
    wp.launch(check_v323_channel_ownership,dim=32,inputs=[net.state,net.dims,out],device=device)
    v=out.numpy()
    assert set(v.flatten().tolist()).issubset({1,6,11})
    np.testing.assert_array_equal(v[:,0],v[:,1])
    np.testing.assert_array_equal(v[:,0],v[:,4])
    assert len(set(v[:,0]))>=2
    assert len(set(v[:,2]))>=2
    assert len(set(v[:,3]))>=2
