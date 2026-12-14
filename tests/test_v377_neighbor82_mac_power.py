"""V377 RF Neighbor82: real Warp PHY/MAC and MATD3 regression + contracts.

Tests are CPU only. The Python 24-byte payload codec is reference
serialization; Warp itself models 82B airtime and snapshots PHY-decodable
header fields in SoA, not byte-by-byte network packets.
"""
from __future__ import annotations
from dataclasses import replace
import math
import struct
import numpy as np
import pytest
import torch

from zhang_xue.communication.neighbor_hello_v377 import (
    NeighborHelloV377,HELLO82_BYTES,HELLO82_PAYLOAD_BYTES,
    HELLO82_US_AT_2MBPS,encode_neighbor_hello_payload_v377,
    decode_neighbor_hello_payload_v377,
)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import ROUTE_TTL_US
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_mask_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

def chain_network(*,neighbor82:bool):
    n=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=3,
        grid_w=2,device='cpu',routing_profile=('neighbor82' if neighbor82 else 'dsdv'),
        neighbor82_v377=neighbor82,enable_peer_telemetry=True,
        upstream_hello_jitter=True,decouple_wait_ack=True,
        overlap_weighted_sinr_optin=True)
    gain=np.zeros((1,4,4),dtype=np.float32)
    for a,b in ((0,1),(1,2),(2,3)):
        gain[0,a,b]=gain[0,b,a]=1e-8
    n.set_channel_gain(gain)
    return n

def test_hello82_wire_reference_layout_and_roundtrip():
    assert HELLO82_BYTES==82
    assert HELLO82_PAYLOAD_BYTES==24
    assert HELLO82_US_AT_2MBPS==328
    v=NeighborHelloV377(sender_id=5,sequence=65535,
        x_m=34.125,y_m=21.25,vx_mps=-9.,vy_mps=1.5,timestamp_us=1_000_000)
    encoded=encode_neighbor_hello_payload_v377(v)
    assert len(encoded)==24 and encoded[:4]==struct.pack("!BBH",1,5,65535)
    r=decode_neighbor_hello_payload_v377(encoded)
    assert r==v

@pytest.mark.parametrize('bad',[
    NeighborHelloV377(-1,1,0.,0.,0.,0.,1),
    NeighborHelloV377(7,1,0.,0.,0.,0.,1),
    NeighborHelloV377(0,-1,0.,0.,0.,0.,1),
    NeighborHelloV377(0,65536,0.,0.,0.,0.,1),
    NeighborHelloV377(0,1,0.,0.,float('nan'),0.,1),
    NeighborHelloV377(0,1,0.,0.,0.,0.,-1),
])
def test_hello82_codec_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        encode_neighbor_hello_payload_v377(bad)

def test_hello82_codec_rejects_wrong_length_or_type():
    v=NeighborHelloV377(1,9,0.,0.,0.,0.,4)
    packet=encode_neighbor_hello_payload_v377(v)
    with pytest.raises(ValueError):
        decode_neighbor_hello_payload_v377(packet[:23])
    with pytest.raises(ValueError):
        decode_neighbor_hello_payload_v377(bytes([2])+packet[1:])
    with pytest.raises(ValueError):
        decode_neighbor_hello_payload_v377(bytes([1,200])+packet[2:])

def test_neighbor82_chain_has_only_direct_links_after_real_mac_hello_and_zero_dv():
    n=chain_network(neighbor82=True)
    n.step(duration_us=1_200_000,max_events=16384)
    state=n.data
    assert int(state['overflow'].numpy()[0])==0
    hops=state['route_hop'].numpy()[0]
    dists=state['route_dist'].numpy()[0]
    for a in range(4):
        for dst in range(4):
            valid=(a==dst or abs(a-dst)==1)
            assert (int(hops[a,dst])==dst)==valid,(a,dst,hops)
            if valid:
                assert dists[a,dst]==(0 if a==dst else 1)
            else:
                assert dists[a,dst]==127
    assert int(state['dsdv_trigger_generated'].numpy()[0])==0
    assert int(state['dsdv_trigger_rebroadcast'].numpy()[0])==0
    assert int(state['dsdv_trigger_rx'].numpy()[0])==0
    assert int(state['stats_control_generated_v312'].numpy()[0])>=8
    # Only one 16-bit sender HELLO sequence is serialized in each frame;
    # full route-table snapshots for all other destinations remain NULL.
    hello_seq=state['hello_dv_seq'].numpy()[0]
    hello_dist=state['hello_dv_dist'].numpy()[0]
    for src in range(4):
        assert int(hello_seq[src,src])>=0
        for dst in range(4):
            if dst!=src:
                assert int(hello_seq[src,dst])==-1
            assert int(hello_dist[src,dst])==127

def test_legacy_DSDV_chain_does_form_twohop_to_confirm_independent_oracle():
    n=chain_network(neighbor82=False)
    n.step(duration_us=1_200_000,max_events=16384)
    h=n.data['route_hop'].numpy()[0]
    assert h[0,2]==1
    assert n.data['route_dist'].numpy()[0,0,2]==2
    assert n.data['hello_dv_dist'].numpy()[0,0,1] in (1,2)

def test_neighbor82_link_expires_without_new_hello():
    n=chain_network(neighbor82=True)
    n.step(duration_us=1_200_000,max_events=16384)
    assert n.data['route_expiry'].numpy()[0,0,1]>n.data['now'].numpy()[0]
    n.set_channel_gain(np.zeros((1,4,4),np.float32))
    n.step(duration_us=ROUTE_TTL_US+150_000,max_events=16384)
    assert n.data['route_expiry'].numpy()[0,0,1]<=n.data['now'].numpy()[0]
    assert int(n.data['dsdv_trigger_generated'].numpy()[0])==0
    assert int(n.data['overflow'].numpy()[0])==0

def test_neighbor82_airtime_is_328us_not_440us_for_same_periodic_hello_count():
    for neighbor,expected in ((True,328),(False,440)):
        n=WarpCompressedRadioNetworkV67(num_envs=1,num_uavs=3,
            grid_w=2,device='cpu',routing_profile=('neighbor82' if neighbor else 'dsdv'),
            neighbor82_v377=neighbor,enable_peer_telemetry=True,
            upstream_hello_jitter=True,decouple_wait_ack=True)
        gain=np.full((1,4,4),1e-8,np.float32)
        for k in range(4):
            gain[0,k,k]=0
        n.set_channel_gain(gain)
        n.dims.hello_power_control=1
        n.step(duration_us=2_000_000,max_events=16384)
        state=n.data
        control=int(state['stats_control_generated_v312'].numpy()[0])
        airtime=state['hello_tx_airtime_us'].numpy()[0]
        assert control==16
        assert int(airtime.sum())==control*expected
        assert int(state['overflow'].numpy()[0])==0

@pytest.mark.parametrize('neighbor,bytes',[(True,82),(False,110)])
def test_v377_actual_6uav_fullflow_and_matd3_gradients(neighbor,bytes):
    x=run_one_hop_cpu_v365(envs=2,steps=8,batch_size=4,seed=44,
        learning_starts=2,updates_per_step=1,power_mode='learned_both',
        hello_frame_bytes=bytes,neighbor82_v377=neighbor,
        actor_obs_mode='compact90',max_learned_power_w=.1,
        ack_power_w=.1,gcs_hello_power_w=.1,max_events_per_step=16384)
    assert x['actor_obs_dim']==90
    assert x['neighbor82_v377']==neighbor
    assert x['hello_size_bytes_actual']==bytes
    assert x['training_updates']==6 and x['replay_transitions_generated']==16
    assert x['mac_overflow_worlds']==0
    assert x['hello_packets']>0 and x['peer_packets']+x['gcs_packets']>0
    assert .025<=x['mean_p_hello_w']<=.100001
    assert .025<=x['mean_p_data_w']<=.100001
    assert all(math.isfinite(x['last_loss'][k]) for k in ('critic_loss','actor_loss'))
    assert abs(x['radio_energy_j']+x['energy_flight_j']-x['energy_total_battery_drain_j'])<.05

@pytest.mark.parametrize('cap',[.05,.1,.5])
def test_v377_learned_power_obeys_cap_with_real_phy_and_critic(cap):
    if cap > .1:
        with pytest.raises(ValueError,match='Neighbor82 RF ceiling is 0.1'):
            run_one_hop_cpu_v365(envs=2,steps=8,batch_size=4,seed=44,
                learning_starts=2,power_mode='learned_both',
                hello_frame_bytes=82,neighbor82_v377=True,
                actor_obs_mode='compact90',max_learned_power_w=cap)
        return
    x=run_one_hop_cpu_v365(envs=2,steps=8,batch_size=4,seed=44,
        learning_starts=2,power_mode='learned_both',
        hello_frame_bytes=82,neighbor82_v377=True,
        actor_obs_mode='compact90',max_learned_power_w=cap,
        ack_power_w=.1,gcs_hello_power_w=.1,max_events_per_step=16384)
    assert x['max_p_hello_setting_w']<=cap+1e-6
    assert x['max_p_data_setting_w']<=cap+1e-6
    assert x['training_updates']==6 and x['mac_overflow_worlds']==0

@pytest.mark.parametrize('bytes,enable',[(82,False),(110,True),(90,True)])
def test_v377_rejects_82_byte_abi_mismatch(bytes,enable):
    with pytest.raises(ValueError):
        make_one_hop_world_v365(envs=1,hello_frame_bytes=bytes,neighbor82_v377=enable)

def test_original_DSDV_unmodified_default_world_and_no_neighbor_flag():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=110)
    assert w.network.dims.neighbor82_v377==0
    assert w.network.dims.route_mode==2
    assert w.network.data['hello_dv_seq'].numpy()[0].max()>=0


def test_neighbor82_sequence_stale_duplicate_and_uint16_wrap_fail_closed():
    """Controlled decoded-HELLO hook tests protocol freshness only, NOT PHY."""
    import warp as wp
    from zhang_xue.gpu.kernels.routing_v312 import v312_inject_decoded_hello_test
    n=chain_network(neighbor82=True)
    n.step(duration_us=1_200_000,max_events=16384)
    rx,tx=0,1
    old=int(n.data["route_seq"].numpy()[0,rx,tx])
    expiry=int(n.data["route_expiry"].numpy()[0,rx,tx])
    now=int(n.data["now"].numpy()[0])
    assert old>0 and expiry>now
    def modify(name,index,val):
        a=n.data[name].numpy()
        a[index]=val
        wp.copy(n.data[name],wp.array(a,dtype=n.data[name].dtype,device=n.device))
    modify('now',(0,),now+12345)
    def send(seq):
        modify('hello_dv_seq',(0,tx,tx),seq)
        wp.launch(v312_inject_decoded_hello_test,dim=1,
                  inputs=[n.state,n.dims,rx,tx],device='cpu')
        wp.synchronize_device('cpu')
        return int(n.data['route_seq'].numpy()[0,rx,tx]),int(n.data['route_expiry'].numpy()[0,rx,tx])
    assert send(old)==(old,expiry), 'duplicate HELLO must not refresh link TTL'
    assert send((old-1)%65536)==(old,expiry), 'old reordered HELLO must not refresh TTL'
    new=(old+1)%65536
    next_seq,next_exp=send(new)
    assert next_seq==new and next_exp>expiry
    # Explicit 65535 ->0 wrap and reject 65534 pre-wrap, still not extending.
    modify('route_seq',(0,rx,tx),65535)
    modify('hello_dv_seq',(0,tx,tx),0)
    wrapped,wrapped_exp=send(0)
    assert wrapped==0 and wrapped_exp>=next_exp
    assert send(65535)==(0,wrapped_exp)

def test_neighbor82_MAC_rejects_nonadjacent_data_even_with_full_phy_signal():
    """The wireless channel can hear far nodes but Actor's mask needs HELLO first."""
    from scripts.gpu.one_hop_world_v365 import hop_mask_v365
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,
        neighbor82_v377=True,max_events_per_step=16384)
    h=hop_mask_v365(w).numpy()[0]
    route=w.network.data['route_hop'].numpy()[0]
    dist=w.network.data['route_dist'].numpy()[0]
    # Any active MASKED receiver must be the exact 1-hop direct table entry.
    for u in range(6):
        assert bool(h[u,0])
        for dest in range(7):
            index=7 if dest==6 else dest+1
            if h[u,index]:
                assert dest!=u
                assert int(route[u,dest])==dest
                assert int(dist[u,dest])==1
