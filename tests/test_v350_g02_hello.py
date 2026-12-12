"""G02 ONLY: DSDV HELLO110 TX/RX, receiver-local cache, timestamps, TTL and reset.

No DATA injection, critic learning, energy reward or mixed mission test.
"""
import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    HELLO_INT_US, HELLO_JITTER_MIN_US, HELLO_JITTER_MAX_US,
    HELLO_V89_TX_US, NEVER_US, ROUTE_TTL_US, ST_TX, UPSTREAM_HELLO_US,
)
from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89


NOISE = 4.3895770929e-13
CCA = 6.30957344e-12
SINR = 3.9810717
POSE = [120., 140., 3., 4.]


def network(*,power=.1,envs=1,jitter=False,gain=2e-11):
    net=WarpCompressedRadioNetworkV67(
        envs,num_uavs=2,grid_w=2,device='cpu',seed=44,routing_profile='dsdv',
        q_cap=8,source_multichannel=False,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,upstream_hello_jitter=jitter,
        enable_peer_telemetry=True,
    )
    net.dims.hello_power_control=1
    wp.to_torch(net.data['hello_due'])[:,1:]=NEVER_US
    wp.to_torch(net.data['hello_power_setting'])[:,0]=power
    wp.to_torch(net.data['hello_offer_pose'])[:,0,:]=torch.tensor(POSE)
    gains=np.zeros((envs,3,3),dtype=np.float32)
    gains[:,0,1]=gain
    net.set_channel_gain(gains)
    return net


def tick(net,duration_us):
    net.step(duration_us=duration_us,max_events=3000,tx_power_w=.1,
             noise_w=NOISE,cca_threshold_w=CCA,snr_threshold=SINR)


@pytest.mark.parametrize('power,should_decode',[(.025,False),(.1,True),(.5,True)])
def test_hello110_only_successful_phy_decode_updates_receiver_cache(power,should_decode):
    net=network(power=power)
    before=net.data['hello_rx_at_us'].numpy()[0,1,0]
    assert before==-1
    tick(net,1200)
    assert (int(net.data['hello_rx_at_us'].numpy()[0,1,0])>=0)==should_decode
    assert (int(net.data['route_hop'].numpy()[0,1,0])==0)==should_decode
    assert int(net.data['hello_tx_airtime_us'].numpy()[0,0])==440
    assert (UPSTREAM_HELLO_US,HELLO_V89_TX_US)==(360,440)
    if should_decode:
        np.testing.assert_allclose(net.data['hello_rx_pose'].numpy()[0,1,0,:],POSE,rtol=0,atol=0)
        assert int(net.data['hello_rx_at_us'].numpy()[0,1,0])==int(net.data['hello_active_at_us'].numpy()[0,0])+HELLO_V89_TX_US
    else:
        np.testing.assert_array_equal(net.data['hello_rx_pose'].numpy()[0,1,0,:],0)


def test_hello_snapshot_is_immutable_mid_frame_and_visible_only_after_decode():
    net=network(power=.5)
    tick(net,400)
    assert int(net.data['state'].numpy()[0,0])==ST_TX
    assert int(net.data['hello_rx_at_us'].numpy()[0,1,0])==-1
    start=int(net.data['hello_active_at_us'].numpy()[0,0])
    wp.to_torch(net.data['hello_power_setting'])[0,0]=.025
    wp.to_torch(net.data['hello_offer_pose'])[0,0,:]=torch.tensor([900.,950.,-7.,-9.])
    tick(net,400)
    assert int(net.data['hello_rx_at_us'].numpy()[0,1,0])==start+HELLO_V89_TX_US
    np.testing.assert_array_equal(net.data['hello_rx_pose'].numpy()[0,1,0,:],POSE)
    assert int(net.data['hello_tx_airtime_us'].numpy()[0,0])==320
    assert float(net.data['frame_tx_power'].numpy()[0,0])==pytest.approx(.5)


def test_periodic_hello_jitter_is_bounded_and_independent_from_110b_airtime():
    net=network(power=.1,jitter=True)
    tick(net,1200)
    due=int(net.data['hello_due'].numpy()[0,0])
    assert HELLO_INT_US+HELLO_JITTER_MIN_US<=due<=HELLO_INT_US+HELLO_JITTER_MAX_US
    assert int(net.data['hello_tx_airtime_us'].numpy()[0,0])==HELLO_V89_TX_US


def test_selective_reset_invalidates_hello_cache_only_in_reset_environment():
    net=network(power=.1,envs=2)
    tick(net,1200)
    before=net.data['hello_rx_at_us'].numpy()[:,1,0].copy()
    assert bool((before>=0).all())
    pose_before=net.data['hello_rx_pose'].numpy()[1,1,0,:].copy()
    net.reset(np.array([1,0],dtype=np.uint8))
    assert int(net.data['hello_rx_at_us'].numpy()[0,1,0])==-1
    np.testing.assert_array_equal(net.data['hello_rx_pose'].numpy()[0,1,0,:],0.)
    assert int(net.data['hello_rx_at_us'].numpy()[1,1,0])==int(before[1])
    np.testing.assert_array_equal(net.data['hello_rx_pose'].numpy()[1,1,0,:],pose_before)


def test_future_hello_timestamp_cannot_become_valid_peer():
    # A malformed/out-of-order clock must never mean a receiver has seen a
    # future HELLO. V347 recipient-ID adapter already rejects this; the V89
    # nearest-first adapter inherited by the V339 pilot must do the same.
    net=network(power=.1)
    wp.to_torch(net.data['now'])[0]=600_000
    wp.to_torch(net.data['hello_rx_at_us'])[0,0,1]=700_000
    wp.to_torch(net.data['hello_rx_pose'])[0,0,1,:]=torch.tensor([250.,260.,2.,3.])
    pose=wp.zeros((1,3,3),dtype=wp.float32,device='cpu')
    vel=wp.zeros((1,2,2),dtype=wp.float32,device='cpu')
    obs=wp.zeros((1,2,549),dtype=wp.float32,device='cpu')
    wp.launch(observe_hello_peers_v89,dim=(1,2),inputs=[net.state,pose,vel,obs,40.],device='cpu')
    peer=obs.numpy()[0,0,514:521]
    assert peer[4]==0, 'HELLO timestamp in the future cannot establish a neighbor'
    assert peer[5]==1 and peer[6]==1


def test_ttl_boundary_excludes_old_hello_and_preserves_last_decoded_pose():
    net=network(power=.1)
    tick(net,1200)
    first=net.data['hello_rx_at_us'].numpy()[0,1,0]
    wp.to_torch(net.data['now'])[0]=int(first)+ROUTE_TTL_US
    pose=wp.zeros((1,3,3),dtype=wp.float32,device='cpu')
    vel=wp.zeros((1,2,2),dtype=wp.float32,device='cpu')
    obs=wp.zeros((1,2,549),dtype=wp.float32,device='cpu')
    wp.launch(observe_hello_peers_v89,dim=(1,2),inputs=[net.state,pose,vel,obs,40.],device='cpu')
    assert obs.numpy()[0,1,514+4]==0
    assert int(net.data['hello_rx_at_us'].numpy()[0,1,0])==int(first)
