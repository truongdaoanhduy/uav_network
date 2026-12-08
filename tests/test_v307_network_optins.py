"""RED/GREEN real Warp packet-event probes for V307 opt-in MAC and SINR.
No claim of full IEEE 802.11 physical-layer or independent SimPy parity.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, ST_IDLE, ST_TX, ST_SIFS, ST_WAIT_ACK, NEVER_US,
)
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.kernels.mac_v67 import _start_v67


def put(net, name, index, value):
    wp.to_torch(net.data[name])[index] = value


def test_flags_are_strictly_opt_in_and_memory_accounted():
    a=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device="cpu")
    assert a.dims.overlap_weighted_sinr_optin==0
    assert a.dims.decouple_wait_ack==0
    # V323 adds eight independent PHY ACK sidecars per radio. Buffer
    # dimensionality is the source-defined ABI even when optional SINR
    # integration is disabled; do not expect the old V307 three floats.
    from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
    r=a.dims.n_radio
    assert a.data["rx_interf_energy"].shape==(1,r+(1+SOURCE_PHY_ACK_CAP)*r*r)
    assert a.data["wait_ack_deadline"].shape==(1,3)
    for name in ("overlap_weighted_sinr_optin","decouple_wait_ack"):
        with pytest.raises(ValueError,match=name):
            WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device="cpu",**{name:1})


@wp.kernel
def _overlap_probe(s: NetworkBuffersV67,d:SimDimsV67):
    # Desired DATA 0->GCS(2) duration 2264 us, ACK interference 1->0 for 120 us.
    # Received desired and interfering powers are both 1e-10W, mean over DATA:
    # SINR weighted ≈ 1e-10 / (N + 1e-10*120/2264) > 6 dB.
    _start_v67(s,d,0,0,2264,2,0,11,0.1,6.31e-12,4.38957709e-13,3.9810717,wp.uint32(0))
    s.now[0]=100
    _start_v67(s,d,0,1,120,0,1,72,0.1,6.31e-12,4.38957709e-13,3.9810717,wp.uint32(0))
    s.now[0]=220
    _finish_tx_v67(s,d,0,1,4.38957709e-13,3.9810717)
    s.now[0]=2264
    _finish_tx_v67(s,d,0,0,4.38957709e-13,3.9810717)


def make_overlap_net(device,overlap):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device=device,
                                   overlap_weighted_sinr_optin=overlap,
                                   enable_peer_telemetry=False)
    gain=np.zeros((1,3,3),np.float32)
    gain[0,0,2]=1.e-9
    gain[0,1,2]=1.e-9
    gain[0,1,0]=1.e-9
    n.set_channel_gain(gain)
    for key,idx,value in [
      ("active_slot",(0,0),0),("q_count",(0,0),1),("q_used",(0,0,0),1),
      ("q_order",(0,0,0),0),("q_dst",(0,0,0),2),("q_src",(0,0,0),0),
      ("q_pid",(0,0,0),11),("q_seq",(0,0,0),42),
      ("q_expiry",(0,0,0),10_000_000),("q_entries",(0,0,0),1),
      ("q_word0",(0,0,0,0),1 << 12),("q_word1",(0,0,0,0),5),
    ]: put(n,key,idx,value)
    return n


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_real_warp_partial_ack_interference_changes_delivery(device):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("No CUDA")
    legacy=make_overlap_net(device,False)
    opted=make_overlap_net(device,True)
    for n in (legacy,opted):
        wp.launch(_overlap_probe,dim=1,inputs=[n.state,n.dims],device=device)
    assert int(legacy.data["stats_gcs"].numpy()[0])==0
    assert int(opted.data["stats_gcs"].numpy()[0])==1


@wp.kernel
def _ack_receive_probe(s:NetworkBuffersV67,d:SimDimsV67):
    # DATA A(0) arrives at B(1) while B is waiting on previous C(2) ACK.
    _finish_tx_v67(s,d,0,0,1e-12,3.9810717)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_decoupled_wait_ack_receives_data_without_aliasing(device):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("No CUDA")
    for toggle in (False,True):
        n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device=device,decouple_wait_ack=toggle)
        s=n.data
        params=[
            ("now",(0,),1000),("state",(0,0),ST_TX),
            ("state",(0,1),ST_IDLE if toggle else ST_WAIT_ACK),
            ("deadline",(0,1),NEVER_US if toggle else 1400),
            ("active_slot",(0,0),0),("active_slot",(0,1),0),
            ("next_hop",(0,0),1),("next_hop",(0,1),2),
            ("tx_pkt_id",(0,0),22),("tx_pkt_id",(0,1),17),
            ("q_order",(0,0,0),0),("q_used",(0,0,0),1),
            ("q_count",(0,0),1),("q_pid",(0,0,0),22),
            ("q_src",(0,0,0),0),("q_dst",(0,0,0),1),
            ("q_type",(0,0,0),1),("q_seq",(0,0,0),22),
            ("q_expiry",(0,0,0),10_000_000),("q_entries",(0,0,0),0),
            ("rx_lock",(0,1),0),("rx_sig",(0,1),1.),
            ("gain",(0,0,1),1.),
        ]
        if toggle:
            params += [
               ("wait_ack_deadline",(0,1),1400),("wait_ack_pid",(0,1),17),
               ("wait_ack_nh",(0,1),2),
            ]
        for name,idx,val in params: put(n,name,idx,val)
        wp.launch(_ack_receive_probe,dim=1,inputs=[n.state,n.dims],device=device)
        assert int(s["state"].numpy()[0,1])==(ST_SIFS if toggle else ST_WAIT_ACK)
        if toggle:
            assert int(s["wait_ack_deadline"].numpy()[0,1])==1400
            assert int(s["wait_ack_pid"].numpy()[0,1])==17
            assert int(s["wait_ack_nh"].numpy()[0,1])==2



@wp.kernel
def _start_crosstick_probe(s:NetworkBuffersV67,d:SimDimsV67):
    s.now[0]=999_500
    _start_v67(s,d,0,0,2264,2,0,11,0.1,6.31e-12,4.38957709e-13,3.9810717,wp.uint32(0))
    s.now[0]=999_600
    _start_v67(s,d,0,1,120,0,1,72,0.1,6.31e-12,4.38957709e-13,3.9810717,wp.uint32(0))


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_weighted_no_double_count_across_step_boundary(device):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("No CUDA")
    net=make_overlap_net(device,True)
    put(net,"hello_due",(0,slice(None)),NEVER_US)
    wp.launch(_start_crosstick_probe,dim=1,inputs=[net.state,net.dims],device=device)
    # 999600..1000000 includes interferer 999600..999720; target DATA
    # continues after the step. No loss or duplication in next window.
    net.step(duration_us=400,max_events=4096)
    assert int(net.data["now"].numpy()[0])==1_000_000
    assert int(net.data["rx_lock"].numpy()[0,2])==0
    net.step(duration_us=1_800,max_events=4096)
    assert int(net.data["stats_gcs"].numpy()[0])==1
    assert int(net.data["rx_lock"].numpy()[0,2])==-1


@wp.kernel
def _switch_b_to_ack(s:NetworkBuffersV67,d:SimDimsV67):
    s.now[0]=1010
    _start_v67(s,d,0,1,120,0,1,22,0.1,6.31e-12,1e-12,3.9810717,wp.uint32(0))


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_wait_ack_timeout_must_not_truncate_other_mac_ack(device):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("No CUDA")
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device=device,
                                       decouple_wait_ack=True)
    s=net.data
    put(net,"hello_due",(0,slice(None)),NEVER_US)
    # Radio B=1 has just agreed to ACK A, but still waits for older C=2
    # data's ACK until t=1100. It sends A's ACK over [1010,1130].
    put(net,"wait_ack_deadline",(0,1),1100)
    put(net,"wait_ack_pid",(0,1),17)
    put(net,"wait_ack_nh",(0,1),2)
    put(net,"retries",(0,1),4)  # Fifth timeout triggers route invalidation
    put(net,"state",(0,1),ST_SIFS)
    put(net,"deadline",(0,1),1010)
    put(net,"ack_dst",(0,1),0)
    put(net,"ack_pid",(0,1),22)
    put(net,"route_hop",(0,1,0),0)
    put(net,"route_hop",(0,1,2),2)
    put(net,"route_expiry",(0,1,2),1_000_000)
    wp.launch(_switch_b_to_ack,dim=1,inputs=[net.state,net.dims],device=device)
    net.step(duration_us=100,max_events=4096)
    assert int(s["state"].numpy()[0,1])==6
    assert int(s["deadline"].numpy()[0,1])==1130
    assert int(s["stats_retry"].numpy()[0])==1
    # Timeout must invalidate C but not route via A, despite next_hop[B]=A.
    assert int(s["route_hop"].numpy()[0,1,2])==-1
    assert int(s["route_hop"].numpy()[0,1,0])==0
    assert int(s["tx_airtime"].numpy()[0,1])==100
    net.step(duration_us=30,max_events=4096)
    assert int(s["state"].numpy()[0,1])==ST_IDLE
    assert int(s["tx_airtime"].numpy()[0,1])==20  # per-window airtime, not cumulative
