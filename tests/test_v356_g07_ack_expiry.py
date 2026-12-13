"""G07 red/green: a timed-out DATA snapshot is no longer a *live* E2E ACK.

Application-level pending expiry is a different concept from UavNetSim's
hop-level PHY AckPacket. Source can only acknowledge a live own snapshot.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67


@wp.kernel
def deliver_g07_ack(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,0,d.gcs_id,seq)


@pytest.mark.parametrize('offset,accept', [(-1,True),(0,False),(1,False)])
def test_ack_at_or_after_expired_snapshot_is_not_live(offset,accept):
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,device='cpu',
        routing_profile='dsdv',source_multichannel=True)
    s=net.data
    wp.to_torch(s['now'])[0]=1_000_000
    wp.to_torch(s['ledger_gen'])[0,0,0,0]=9
    wp.to_torch(s['ledger_pos'])[0,0,0,0]=128
    dst=wp.array(np.array([[2,-1]],np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device='cpu')
    idx=1 # 0->GCS(2) in W=1 pending, ignoring self
    assert int(s['pending_valid'].numpy()[0,0,idx])==1
    seq=int(s['pending_seq'].numpy()[0,0,idx])
    expiry=int(s['pending_expiry'].numpy()[0,0,idx])
    wp.to_torch(s['now'])[0]=expiry+offset
    wp.launch(deliver_g07_ack,dim=1,inputs=[net.state,net.dims,seq],device='cpu')
    assert int(s['stats_e2e'].numpy()[0])==int(accept)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,0])==(9 if accept else -1)
    assert int(s['pending_valid'].numpy()[0,0,idx])==(0 if accept else 1)
    assert int(s['overflow'].numpy()[0])==0
