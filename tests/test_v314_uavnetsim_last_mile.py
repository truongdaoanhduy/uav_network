"""V314 real-source/UavNetSim last-mile parity regressions.

1. DSDV HELLO must update custom local sensor telemetry after a decoded
   original-style HELLO. Telemetry is an EXPLICIT custom 20B extension.
2. Heldout completed episodes must report GCS PDR without needing to reset.
3. Source generator must inspect DSDV, not Greedy, for DSDV timers/jitter.
"""
from pathlib import Path
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.metrics_v313 import read_production_metrics

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
ROOT=Path(__file__).resolve().parents[1]


def _set(net,key,index,value):
    a=net.data[key].numpy();a[index]=value
    wp.copy(net.data[key],wp.array(a,dtype=net.data[key].dtype,device=net.device))


@pytest.mark.parametrize('device',DEVICES)
def test_dsdv_successful_rf_hello_updates_local_peer_pose_and_route(device):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device=device,
        routing_profile='dsdv',enable_peer_telemetry=True,
        upstream_hello_jitter=True,enable_strongest_capture=True,
        cw_inclusive_upper=0,decouple_wait_ack=True,
    )
    poses=np.array([[[12.,22.,1.5,-1.],[45.,55.,0.,0.],[0.,0.,0.,0.]]],np.float32)
    wp.copy(net.data['hello_offer_pose'],wp.array(poses,dtype=wp.float32,device=device))
    g=np.full((1,3,3),9.88096121e-9,dtype=np.float32)
    for i in range(3):g[0,i,i]=0
    net.set_channel_gain(g)
    for _ in range(2):net.step(duration_us=1_000_000,max_events=4096)
    assert int(net.data['route_hop'].numpy()[0,1,0])==0
    received=int(net.data['hello_rx_at_us'].numpy()[0,1,0])
    assert received >=0,'Route HELLO delivered but actor telemetry remains missing'
    assert np.array_equal(net.data['hello_rx_pose'].numpy()[0,1,0],poses[0,0])


@pytest.mark.parametrize('device',DEVICES)
def test_completed_heldout_worlds_are_counted_without_radio_reset(device):
    net=WarpCompressedRadioNetworkV67(
        num_envs=2,num_uavs=1,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',pdr_cohort_v308_optin=True,
    )
    net.dims.enable_pdr_audit=1
    _set(net,'now',(0,),1_000_000)
    _set(net,'pdr_gcs_offered',(0,),2)
    _set(net,'pdr_gcs_received',(0,),1)
    _set(net,'stats_gcs_delivery_delay_us_v312',(0,),3000)
    _set(net,'pdr_seq_v308',(0,0,0),7)
    _set(net,'pdr_expiry_v308',(0,0,0),8_000_000)
    _set(net,'pdr_gcs_offered',(1,),3)
    _set(net,'pdr_gcs_received',(1,),2)
    m=read_production_metrics(net,terminal_worlds=np.array([True,False]))
    assert m['completed_episodes_count']==1
    assert m['completed_gcs_offered']==2
    assert m['completed_gcs_received']==1
    assert m['completed_episode_delivery_ratio_percent']==50.0
    assert m['completed_unreceived_censored_by_reset']==1
    assert m['completed_mean_gcs_e2e_delay_ms']==3.0
    assert m['active_episode_gcs_offered']==3
    assert m['active_episode_gcs_received']==2
    assert m['all_at_stop_gcs_offered']==5
    assert m['all_at_stop_gcs_received']==3


def test_dsdv_source_generator_watches_actual_dsdv_source():
    from scripts.gpu import generate_v311_uavnetsim_source as source
    assert 'routing/dsdv/dsdv.py' in source.WATCHED
    assert 'routing/dsdv/dsdv_routing_table.py' in source.WATCHED
    import inspect
    assert "'DSDV'" in inspect.getsource(source.build_snapshot)
    assert "routing/dsdv/dsdv.py" in inspect.getsource(source._jitter_from_ast)



@pytest.mark.parametrize('device',DEVICES)
def test_dsdv_first_hello_t0_matches_original_uavnetsim(device):
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE
    net=WarpCompressedRadioNetworkV67(
        num_envs=2,num_uavs=2,grid_w=2,q_cap=8,device=device,
        routing_profile='dsdv',
    )
    assert np.all(net.data['hello_due'].numpy()==0)
    assert np.all(net.data['tx_power_current'].numpy()==SOURCE['tx_power_w'])



def test_original_simpy_dsdv_first_hello_generated_at_time_zero():
    """Unmodified upstream DSDV coroutine, not a guessed timing model."""
    import queue, simpy, sys
    from types import SimpleNamespace
    sys.path.insert(0,str(ROOT/'third_party/UavNetSim'))
    from routing.dsdv.dsdv import Dsdv
    from utils import config

    env=simpy.Environment()
    sim=SimpleNamespace(env=env,seed=44,
                        metrics=SimpleNamespace(control_packet_num=0))
    q=queue.Queue()
    node=SimpleNamespace(
        identifier=1, simulator=sim,
        channel_assigner=SimpleNamespace(channel_assign=lambda:1),
        transmitting_queue=q, sleep=False, waiting_list=[],
    )
    sim.drones=[node]
    src=Dsdv(sim,node)
    env.run(until=1)
    assert q.qsize()==1
    hello=q.get_nowait()
    assert hello.creation_time==0
    assert hello.packet_length==config.HELLO_PACKET_LENGTH
    assert hello.type=='periodic'
    assert src.routing_table.table[1][2]==1*2+2
