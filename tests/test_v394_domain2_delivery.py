"""V394 D2 data-frame CPU verification: provenance, raw counts, trigger age, HWM."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from tests.test_v362_gcs_novelty_antispam import _deliver


def raw_net(profile='dsdv'):
    return WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,
        q_cap=16,k_entries=3,device='cpu',routing_profile=profile,
        source_multichannel=True,neighbor82_v377=profile=='neighbor82',
        enable_peer_telemetry=profile=='neighbor82',aoi_ewma=False)


def test_d2_05_raw_count_network_accepts_new_gen_with_monotonic_counts():
    n=raw_net('neighbor82')
    _deliver(n,seq=11,entries=((0,1,5,3,0),),t=1_000_000)
    assert int(n.data['ledger_pos'].numpy()[0,2,0,1])==3
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==3
    _deliver(n,seq=12,entries=((0,1,6,3,0),),t=1_100_000)
    assert int(n.data['ledger_pos'].numpy()[0,2,0,1])==3
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==3
    assert int(n.data['ledger_gen'].numpy()[0,2,0,1])==5  # no fake rejuvenation without new counts


def test_d2_06_max_high_watermark_and_packet_timestamp_separation():
    n=raw_net()
    _deliver(n,seq=11,entries=((0,1,5,3,0),),t=1_000_000)
    _deliver(n,seq=12,entries=((1,1,6,1,0),),t=1_200_000)
    assert int(n.data['gcs_max_pos_hwm'].numpy()[0,1])==3
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==3
    assert int(n.data['gcs_novel_evidence_v362'].numpy()[0])==2
    _deliver(n,seq=13,entries=((1,1,7,4,0),),t=1_300_000)
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==4
    assert int(n.data['gcs_max_pos_hwm'].numpy()[0,1])==4
    _deliver(n,seq=14,entries=((0,1,8,9,0),),t=1_400_000)
    assert int(n.data['gcs_max_pos_hwm'].numpy()[0,1])==8
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==8
    assert int(n.data['gcs_latest'].numpy()[0,1])==8
    assert int(n.data['gcs_trigger_gen'].numpy()[0,1])==8
    assert int(n.data['gcs_trigger_rx_us'].numpy()[0,1])==1_400_000
    _deliver(n,seq=15,entries=((1,1,7,5,0),),t=1_500_000)
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==8
    assert int(n.data['gcs_latest'].numpy()[0,1])==8
    assert int(n.data['gcs_trigger_gen'].numpy()[0,1])==7
    assert int(n.data['gcs_trigger_rx_us'].numpy()[0,1])==1_500_000
    n.reset(np.array([1],dtype=np.uint8))
    for k in ('gcs_max_pos_hwm','gcs_max_neg_hwm'):
        assert not n.data[k].numpy().any()
    assert np.all(n.data['gcs_trigger_gen'].numpy()==-1)
    assert np.all(n.data['gcs_trigger_rx_us'].numpy()==-1)


def test_d2_06_uq88_256_equals_one_not_256():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=16,
         k_entries=3,device='cpu',routing_profile='dsdv',source_multichannel=True,aoi_ewma=True)
    _deliver(n,seq=11,entries=((0,1,5,256,0),),t=1_000_000)
    assert int(n.data['gcs_max_gain_v364'].numpy()[0])==1
    assert int(n.data['gcs_max_pos_hwm'].numpy()[0,1])==256


def test_d2_05_neighbor82_100mw_real_phy_mac_ack_e2e_cpu_18_steps():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    assert w.params.static_raw_count and w.params.enforce_xue_blackout_c3_v395
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    destination=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1,dtype=torch.float32)  # Miền1 Neighbor82 physical cap
    for _ in range(18):
        w.step_radio_power(xy,destination,power,power)
        assert int(w.network.data['overflow'].numpy()[0])==0
    state=w.network.data
    gcs=int(state['stats_gcs'].numpy()[0])
    ack=int(state['stats_e2e'].numpy()[0])
    assert gcs>=18 and ack==gcs,(gcs,ack)
    assert int(state['gcs_novel_evidence_v362'].numpy()[0])>0
    assert int((state['ledger_gen'].numpy()[0,6]>=0).sum())>0
