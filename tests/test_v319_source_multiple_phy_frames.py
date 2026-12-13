"""Original UavNetSim Channel frame-by-frame overlap decoding on CPU and CUDA.

Reproduction: original Channel._deliver SUCCESS at t=260us for late stronger
packet102, FAIL at t=300us for earlier weaker packet101. Old Warp first-lock
wrongly discards later packet102. New MAC PHY must decode it independently.
"""
from pathlib import Path
import sys
import math
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, UAVNETSIM_TX_POWER_W, UAVNETSIM_CCA_W, UAVNETSIM_NOISE_W, UAVNETSIM_SNR_TH_LIN, ST_IDLE, PKT_DATA
from zhang_xue.gpu.kernels.mac_v67 import _start_v67, _source_overlap_energy_v319, _source_frame_sinr_v319
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67

@wp.kernel
def two_source_phy_overlap_test(s: NetworkBuffersV67,dims: SimDimsV67,
                                results: wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    for tx in range(dims.n_radio):
        s.state[e,tx]=wp.int8(ST_IDLE)
    for k in range(2):
        tx = 0 if k == 0 else 2
        s.q_used[e,tx,0]=wp.uint8(1)
        s.q_count[e,tx]=wp.uint8(1)
        s.q_order[e,tx,0]=wp.uint8(0)
        s.q_type[e,tx,0]=wp.uint8(PKT_DATA)
        s.q_pid[e,tx,0]=101 if tx==0 else 102
        s.q_src[e,tx,0]=wp.int8(tx)
        s.q_dst[e,tx,0]=wp.int8(1)
        s.q_seq[e,tx,0]=101 if tx==0 else 102
        s.q_expiry[e,tx,0]=10_000_000
        s.q_entries[e,tx,0]=wp.uint8(0)
        s.active_slot[e,tx]=wp.int16(0)
        s.next_hop[e,tx]=wp.int8(1)
        s.route_expiry[e,tx,1]=10_000_000
        s.route_hop[e,tx,1]=wp.int8(1)
    s.now[e]=0
    _start_v67(s,dims,e,0,300,1,0,101,float(UAVNETSIM_TX_POWER_W),
        float(UAVNETSIM_CCA_W),float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN),wp.uint32(0))
    _source_overlap_energy_v319(s,dims,e,60,float(UAVNETSIM_TX_POWER_W))
    s.now[e]=60
    _start_v67(s,dims,e,2,200,1,0,102,float(UAVNETSIM_TX_POWER_W),
        float(UAVNETSIM_CCA_W),float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN),wp.uint32(0))
    _source_overlap_energy_v319(s,dims,e,260,float(UAVNETSIM_TX_POWER_W))
    s.now[e]=260
    strong=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,2,1,0,200,float(UAVNETSIM_NOISE_W))
    results[e,0]=float(4.3429448190325175)*wp.log(strong)
    _finish_tx_v67(s,dims,e,2,float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN))
    _source_overlap_energy_v319(s,dims,e,300,float(UAVNETSIM_TX_POWER_W))
    s.now[e]=300
    weak=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,0,1,0,300,float(UAVNETSIM_NOISE_W))
    results[e,1]=float(4.3429448190325175)*wp.log(weak)
    _finish_tx_v67(s,dims,e,0,float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN))
    results[e,2]=float(s.stats_peer[e])
    results[e,3]=float(s.overflow[e])
    results[e,4]=float(s.rx_lock[e,1])

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_source_original_late_strong_phy_frame_reception(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('No CUDA')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',enable_strongest_capture=True,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True)
    r_n=4
    g=np.zeros((1,r_n,r_n),dtype=np.float32)
    pos=[100.0,0.0,10.0,200.0]
    g1=(299792458.0/(2.4e9*4*math.pi))**2
    for tx in range(r_n):
        for rx in range(r_n):
            if tx!=rx:
                g[0,tx,rx]=g1/max(1.0,abs(pos[tx]-pos[rx]))**2
    net.set_channel_gain(g)
    out=wp.zeros((1,5),dtype=wp.float32,device=device)
    wp.launch(two_source_phy_overlap_test,dim=1,inputs=[net.state,net.dims,out],device=device)
    row=out.numpy()[0]
    assert row[0] == pytest.approx(19.998071,abs=0.05),row
    assert row[1] == pytest.approx(-18.239116,abs=0.05),row
    assert row[2] == 1.0,row  # only strong packet delivered
    assert row[3] == 0.0,row
    assert row[4] == -1.0,row # no first-acquired lock in source DSDV mode
