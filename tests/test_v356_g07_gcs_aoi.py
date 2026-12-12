"""G07 source-based GCS AoI consistency: freshest gen/time stay paired.

Use the actual Warp packet receiver and its 8-byte DS entry; packet sender's
origin (UAV) is independent from relay's next-hop identity.
"""
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_TTL_US


@wp.kernel
def g07_rx_data_packet(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_data_v67(s,d,0,d.gcs_id,0,0,0,seq)


def inject_test_packet(net,*,when:int,packet_seq:int,org:int,cid:int,gen:int,
                       pos:int,neg:int=0):
    s=net.data
    wp.to_torch(s['now'])[0]=when
    wp.to_torch(s['q_entries'])[0,0,0]=1
    wp.to_torch(s['q_expiry'])[0,0,0]=when+PKT_TTL_US
    wp.to_torch(s['q_word0'])[0,0,0,0]=(org&0x7) | (cid<<3) | (gen<<12)
    wp.to_torch(s['q_word1'])[0,0,0,0]=(pos&0xffff) | (neg<<16)
    wp.launch(g07_rx_data_packet,dim=1,inputs=[net.state,net.dims,packet_seq],device='cpu')


def test_multisource_out_of_order_older_gen_does_not_refresh_gcs_latest_age():
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=16,k_entries=1,
        device='cpu',routing_profile='dsdv',source_multichannel=True,
        aoi_ewma=True)
    s=net.data
    cid=1
    inject_test_packet(net,when=1000,packet_seq=11,org=0,cid=cid,gen=7,pos=256)
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    first=int(s['gcs_last_rx_us'].numpy()[0,cid])
    assert first==1000
    # Another UAV's evidence is novel, but its generation is older; GCS AoI
    # must remain paired with the freshest generation (=7), not RX time 2000.
    inject_test_packet(net,when=2000,packet_seq=12,org=1,cid=cid,gen=5,pos=512)
    assert int(s['ledger_gen'].numpy()[0,2,1,cid])==5
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==first
    # Same freshest generation with larger counts does NOT overwrite an EWMA
    # immutable origin/cell sample, and does not refresh the latest AoI.
    inject_test_packet(net,when=3000,packet_seq=13,org=0,cid=cid,gen=7,pos=768)
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==first
    # Identical same-origin generation/count with a new DATA seq still
    # cannot refresh AoI without a new DS entry.
    before=int(s['gcs_last_rx_us'].numpy()[0,cid])
    inject_test_packet(net,when=4000,packet_seq=14,org=0,cid=cid,gen=7,pos=768)
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==before
    assert int(s['overflow'].numpy()[0])==0
    # A truly newer generation must advance both fields as a pair.
    inject_test_packet(net,when=5000,packet_seq=15,org=1,cid=cid,gen=8,pos=640)
    assert int(s['gcs_latest'].numpy()[0,cid])==8
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==5000
