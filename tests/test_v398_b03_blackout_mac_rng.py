"""RED/GREEN: NEW-B-03 / NEW-C-04 / NEW-D-04 blackout MAC RNG guards.

Directly invoke the PRODUCTION Warp @wp.func via a tiny probe kernel.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67,SimDimsV67,ST_DIFS,ST_BACKOFF,NEVER_US,
)
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93


@wp.kernel
def probe_prepare(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.uint32)):
    e=wp.tid()
    t=int(s.now[e])
    out[e]=_prepare_starts_v93(s,d,e,t,.1,1.0e-8)


def setval(n,name,idx,value):
    a=n.data[name].numpy().copy();a[idx]=value;n.data[name].assign(a)


def network():
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,device="cpu",q_cap=16,
        routing_profile="neighbor82",neighbor82_v377=True,
        enable_peer_telemetry=True)
    n.data["hello_due"].fill_(NEVER_US)
    return n


@pytest.mark.parametrize("blackout",[True,False])
def test_b03_difs_blackout_does_not_consume_mac_rng_or_modify_backoff(blackout):
    n=network()
    now=int(n.data["now"].numpy()[0])
    setval(n,"state",(0,0),ST_DIFS)
    setval(n,"deadline",(0,0),now)
    setval(n,"hello_pending",(0,0),1)
    setval(n,"radio_in_blackout_v396",(0,0),int(blackout))
    rng_before=n.data["rng"].numpy().copy()
    rem_before=n.data["backoff_rem"].numpy().copy()
    result=wp.zeros((1,),dtype=wp.uint32,device="cpu")
    wp.launch(probe_prepare,dim=1,inputs=[n.state,n.dims,result],device="cpu")
    rng_after=n.data["rng"].numpy().copy()
    if blackout:
        np.testing.assert_array_equal(rng_before,rng_after)
        np.testing.assert_array_equal(rem_before,n.data["backoff_rem"].numpy())
        assert int(result.numpy()[0]) & 1 == 0
    else:
        assert int(rng_after[0,0])!=int(rng_before[0,0])


def test_d04_backoff_blackout_never_sets_ready_mask():
    n=network()
    now=int(n.data["now"].numpy()[0])
    setval(n,"state",(0,0),ST_BACKOFF)
    setval(n,"deadline",(0,0),now)
    setval(n,"hello_pending",(0,0),1)
    setval(n,"radio_in_blackout_v396",(0,0),1)
    result=wp.zeros((1,),dtype=wp.uint32,device="cpu")
    wp.launch(probe_prepare,dim=1,inputs=[n.state,n.dims,result],device="cpu")
    assert int(result.numpy()[0]) & 1 == 0

def test_b03_blackout_mid_tx_does_not_charge_main_data_airtime_or_consume_packet():
    from zhang_xue.gpu.state_v67 import ST_TX, PKT_DATA
    n=network()
    t=int(n.data["now"].numpy()[0])
    setval(n,"state",(0,0),ST_TX)
    setval(n,"deadline",(0,0),t+25)
    setval(n,"active_slot",(0,0),0)
    setval(n,"next_hop",(0,0),int(n.dims.gcs_id))
    setval(n,"q_used",(0,0,0),1)
    setval(n,"q_count",(0,0),1)
    setval(n,"q_type",(0,0,0),PKT_DATA)
    setval(n,"q_expiry",(0,0,0),t+10_000_000)
    setval(n,"q_dst",(0,0,0),int(n.dims.gcs_id))
    setval(n,"q_entries",(0,0,0),1)
    setval(n,"radio_in_blackout_v396",(0,0),1)
    n.step(duration_us=1000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    assert int(n.data["tx_airtime"].numpy()[0,0])==0
    assert int(n.data["data_tx_airtime_us"].numpy()[0,0])==0
    assert int(n.data["q_count"].numpy()[0,0])==1
    assert int(n.data["stats_gcs"].numpy()[0])==0


def test_b03_backoff_progress_is_saved_without_consuming_rng_during_blackout():
    n=network()
    now=int(n.data["now"].numpy()[0])
    setval(n,"state",(0,0),ST_BACKOFF)
    setval(n,"deadline",(0,0),now+120)
    setval(n,"backoff_rem",(0,0),120)
    setval(n,"radio_in_blackout_v396",(0,0),1)
    rng=n.data["rng"].numpy().copy()
    n.step(duration_us=1000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    assert int(n.data["backoff_rem"].numpy()[0,0])==120
    assert int(n.data["frozen"].numpy()[0,0])==1
    np.testing.assert_array_equal(n.data["rng"].numpy(),rng)


def test_b03_hello_blackout_postpone_preserves_jitter_when_enabled():
    from zhang_xue.gpu.state_v67 import HELLO_INT_US, HELLO_JITTER_MIN_US, HELLO_JITTER_MAX_US
    n=network()
    n.dims.upstream_hello_jitter=1
    now=int(n.data["now"].numpy()[0])
    setval(n,"hello_due",(0,0),now)
    setval(n,"radio_in_blackout_v396",(0,0),1)
    n.step(duration_us=2000,max_events=10000)
    assert int(n.data["overflow"].numpy()[0])==0
    postponed=int(n.data["hello_due"].numpy()[0,0])
    jitter=postponed-now-HELLO_INT_US
    assert HELLO_JITTER_MIN_US<=jitter<=HELLO_JITTER_MAX_US


def test_b03_update_phy_failed_mask_preserves_blackout_state():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(
        envs=1,seed=44,device="cpu",hello_frame_bytes=82,
        neighbor82_v377=True,learned_ack_power_v392=True,horizon=8)
    w.blackout_wp.assign(np.array([[0,0,5000],[0,0,5000],[0,0,5000]],dtype=np.int32))
    # Mark failed before PHY update; radio_blackout MUST be frozen.
    w.network.data["radio_in_blackout_v396"].zero_()
    w.buffers["failed"].fill_(1)
    w._update_phy(w.buffers["failed"])
    assert int(w.network.data["radio_in_blackout_v396"].numpy()[0,0])==0
