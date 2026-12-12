"""Original UavNetSim PHY/MAC two-source hidden-terminal event oracle.

Both UAVs transmit towards one GCS. The senders are NLoS to one another,
LoS to GCS; actual original CsmaCa and Channel run without modification.
"""
from pathlib import Path
import random
import numpy as np
import pytest
import warp as wp
from scripts.gpu.audit_v315_mac_traces import oracle,put
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])

def replay(device,seed=44,stop_us=810):
    coords=[(-300.,0.,50.),(300.,0.,50.),(0.,0.,50.)]
    overrides={(0,1):False,(1,0):False}
    schedule=[{'src':i,'dst':2,'next_hop':2,'pid':i+1,'payload_bytes':20}
              for i in (0,1)]
    source=oracle.run_simpy_timeline(
        coords=coords,schedule=schedule,seed=seed,duration_us=stop_us,
        use_feed_packet=True,next_hop_tables={0:{2:2},1:{2:2}},
        los_overrides=overrides)
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device=device,
        routing_profile='dsdv',cw_inclusive_upper=0,
        enable_strongest_capture=True,upstream_hello_jitter=True,
        overlap_weighted_sinr_optin=True,decouple_wait_ack=True)
    for r in range(3):
        put(net,'hello_due',(0,r),NEVER_US)
        put(net,'dsdv_purge_due',(0,r),NEVER_US)
    net.set_channel_gain(oracle.build_gain_matrix(coords,overrides))
    for i in (0,1):
        put(net,'route_hop',(0,i,2),2)
        put(net,'route_dist',(0,i,2),1)
        put(net,'route_seq',(0,i,2),4)
        put(net,'route_expiry',(0,i,2),NEVER_US)
    rng={}
    for i in (0,1):
        r=random.Random(i+seed+5)
        first=r.randint(0,30)
        second=r.randint(0,62)
        rng[i]=oracle.warp_rng_preimage(first,second_slot=second)
    oracle._inject_warp_packets(net,[{'radio':i,'dst':2,'entries':1,
             'pid':i+1,'src':i,'seq':i+1} for i in (0,1)],rng_overrides=rng)
    warp=oracle._trace_warp_events(net,stop_time_us=stop_us)
    src_data=[(int(x['source']),int(x['time_us']),int(x['duration_us']))
              for x in source['data_tx']]
    gpu_data=[(int(x['radio']),int(x['time_us']),
               int(x['deadline_us']-x['time_us']))
              for x in warp['tx_starts'] if x['state']=='TX' and x['time_us']<stop_us]
    src_ack=[(int(x['source']),int(x['time_us'])) for x in source['ack_tx']]
    gpu_ack=[(int(x['radio']),int(x['time_us'])) for x in warp['tx_starts'] if x['state']=='TX_ACK' and x['time_us']<stop_us]
    return src_data,gpu_data,src_ack,gpu_ack,source['delivered_unique'],warp['ending_stats']

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('seed',(44,45,46,47,77,99,101,103,555,1234))
def test_two_sources_nlos_hidden_terminal_source_mac_trace(device,seed):
    src,gpu,acks,acks_gpu,arrived,stat=replay(device,seed=seed)
    assert src==gpu,(src,gpu)
    assert acks==acks_gpu,(acks,acks_gpu)
    assert arrived==stat['stats_gcs']
    assert stat['overflow']==0



def test_source_hidden_terminal_seed1234_frozen_backoff_not_readmitted():
    # Upstream packet_coming is NOT called again for interrupted CsmaCa.listen.
    # Previously Warp erroneously inserted feed_packet's 10us polling delay,
    # transmitting at 638us instead of the original source's 630us.
    src,gpu,acks,acks_gpu,delivered,metrics=replay('cpu',seed=1234)
    assert src==gpu==[(0,100,312),(1,630,312)]
    assert acks==acks_gpu==[(2,422)]
    assert delivered==metrics['stats_gcs']==1
