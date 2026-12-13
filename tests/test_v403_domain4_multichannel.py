"""V403 opt-in 3-channel Neighbor82 and blackout CCA RED/GREEN."""
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
import pytest
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (NetworkBuffersV67,SimDimsV67,ST_TX)
from zhang_xue.gpu.kernels.mac_storage_v383 import _channel_next_v323,_channel_overlaps_v323
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384


@wp.kernel
def sample_source_channels(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.int32)):
    e=wp.tid()
    for j in range(8):
        out[e,j]=_channel_next_v323(s.hello_rng,d.n_radio,d.source_multichannel,e,0)


def test_d4_08_locked_default_and_explicit_3channel_ablation():
    default=make_one_hop_world_v365(envs=1,seed=44,device="cpu",hello_frame_bytes=82,
                                    neighbor82_v377=True)
    assert default.network.dims.source_multichannel==0
    w=make_one_hop_world_v365(envs=16,seed=44,device="cpu",hello_frame_bytes=82,
                               neighbor82_v377=True,source_multichannel=True)
    assert w.params.source_multichannel is True
    assert w.network.dims.source_multichannel==1
    channels=wp.zeros((16,8),dtype=wp.int32,device="cpu")
    wp.launch(sample_source_channels,16,[w.network.state,w.network.dims,channels],device="cpu")
    unique=set(map(int,channels.numpy().ravel()))
    assert unique=={1,6,11},unique
    assert _channels_disjoint_cpu(w.network.dims.source_multichannel)

@wp.kernel
def _overlap_probe(d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    out[0]=_channel_overlaps_v323(d.source_multichannel,1,6)
    out[1]=_channel_overlaps_v323(d.source_multichannel,6,11)
    out[2]=_channel_overlaps_v323(d.source_multichannel,1,11)
    out[3]=_channel_overlaps_v323(d.source_multichannel,6,6)

def _channels_disjoint_cpu(mode):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,
        routing_profile='neighbor82',neighbor82_v377=True,source_multichannel=True,enable_peer_telemetry=True,device="cpu")
    out=wp.zeros(4,dtype=wp.int32,device="cpu")
    wp.launch(_overlap_probe,1,[n.dims,out],device="cpu")
    return list(map(int,out.numpy()))==[0,0,0,1]


def test_d4_08_rejects_invalid_boolean_flag():
    with pytest.raises(ValueError,match="source_multichannel"):
        make_one_hop_world_v365(envs=1,seed=44,device="cpu",hello_frame_bytes=82,
                                 neighbor82_v377=True,source_multichannel=1)


@wp.kernel
def _blackout_cca_probe(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(1)
    s.gain[e,0,1]=1e-5
    s.rx_interf_last_us[e,0]=0
    s.radio_in_blackout_v396[e,1]=wp.uint8(1 if e==0 else 0)
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,e,500,0.1,1e-12)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_14_blackout_does_not_accumulate_false_cca_busy(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable here")
    n=WarpCompressedRadioNetworkV67(2,num_uavs=2,grid_w=2,q_cap=8,
            routing_profile='neighbor82',neighbor82_v377=True,
            enable_peer_telemetry=True,device=device)
    n.dims.radio_listen_energy=1
    wp.launch(_blackout_cca_probe,2,[n.state,n.dims],device=device)
    busy=n.data['rx_decoded_airtime_us'].numpy()
    assert int(busy[0,1])==0
    assert int(busy[1,1])==500

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_08_multichannel_two_step_three_rf_real_world_smoke(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA is available on Vast only')
    import torch
    w=make_one_hop_world_v365(envs=2,seed=44,device=device,hello_frame_bytes=82,
       neighbor82_v377=True,learned_ack_power_v392=True,source_multichannel=True,
       horizon=8)
    xy=wp.zeros((2,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((2,6),dtype=wp.int32,device=device)
    powers=torch.full((2,6),.075,dtype=torch.float32,device=device)
    for t in range(2):
        w.step_radio_power(xy,dest,powers,powers,ack_power_w=powers,strict=device=='cpu')
        assert not bool(w.network.data['overflow'].numpy().any())
    assert w.network.dims.source_multichannel==1
