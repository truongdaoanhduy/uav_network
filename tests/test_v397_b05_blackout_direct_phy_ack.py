"""RED->GREEN regression for B-05: PHY direct ACK interrupted by blackout.

Uses production Warp event kernel / sidecar layout; not a mocked scheduler.
"""
import numpy as np
import pytest

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US, SOURCE_PHY_ACK_CAP, TX_MAC_ACK_US


def _source_network():
    n = WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, device="cpu",
        routing_profile="neighbor82", neighbor82_v377=True,
        enable_peer_telemetry=True,
    )
    assert n.dims.route_mode == 2
    n.data["hello_due"].fill_(NEVER_US)
    n.data["source_listen_poll_due"].fill_(NEVER_US)
    n.data["now"].fill_(10_000)
    n.data["rx_interf_last_us"].fill_(10_000)
    return n


def _seed_sidecar(n, *, slot=0, tx=1, dest=0, remaining=30, due=False):
    ix = tx + slot * n.dims.n_radio
    now = int(n.data["now"].numpy()[0])
    for name, value in (
        ("direct_ack_due", now+remaining if due else NEVER_US),
        ("direct_ack_end", NEVER_US if due else now+remaining),
        ("direct_ack_dst", dest),
        ("direct_ack_pid", 1000+slot),
        ("direct_ack_power_v392", .025),
    ):
        arr = n.data[name].numpy().copy()
        arr[0,ix] = value
        n.data[name].assign(arr)
    return ix


@pytest.mark.parametrize("remaining", [1, 30, TX_MAC_ACK_US-1])
def test_blackout_cancels_cross_tick_ack_without_negative_airtime(remaining):
    assert 0 < remaining < TX_MAC_ACK_US
    n = _source_network()
    tx = 1
    ix = _seed_sidecar(n, tx=tx, remaining=remaining)
    flag = n.data["radio_in_blackout_v396"].numpy().copy()
    flag[0,tx] = 1
    n.data["radio_in_blackout_v396"].assign(flag)
    before_ok = int(n.data["source_direct_ack_phy_ok"].numpy()[0])
    before_mac = int(n.data["stats_mac_ack"].numpy()[0])
    n.step(duration_us=TX_MAC_ACK_US+10, max_events=10000)
    assert int(n.data["overflow"].numpy()[0]) == 0
    assert int(n.data["tx_airtime"].numpy()[0,tx]) == 0
    assert int(n.data["direct_ack_end"].numpy()[0,ix]) == NEVER_US
    assert int(n.data["direct_ack_due"].numpy()[0,ix]) == NEVER_US
    assert int(n.data["direct_ack_dst"].numpy()[0,ix]) == -1
    assert int(n.data["direct_ack_pid"].numpy()[0,ix]) == -1
    assert int(n.data["source_direct_ack_phy_ok"].numpy()[0]) == before_ok
    assert int(n.data["stats_mac_ack"].numpy()[0]) == before_mac
    assert float(n.data["ack_extra_energy_j_v392"].numpy()[0,tx]) == pytest.approx(0.0,abs=1.e-12)
    # The actor may leave blackout next tick; a cancelled ACK must never revive.
    n.data["radio_in_blackout_v396"].zero_()
    n.step(duration_us=TX_MAC_ACK_US+10, max_events=10000)
    assert int(n.data["overflow"].numpy()[0]) == 0
    assert int(n.data["tx_airtime"].numpy()[0,tx]) == 0
    assert int(n.data["direct_ack_dst"].numpy()[0,ix]) == -1


def test_blackout_cancels_all_independent_ack_slots_and_pending_sifs():
    n = _source_network()
    tx = 1
    ids = [_seed_sidecar(n, slot=k, tx=tx, remaining=1+k, due=(k%2==1))
           for k in range(SOURCE_PHY_ACK_CAP)]
    flag = n.data["radio_in_blackout_v396"].numpy().copy()
    flag[0,tx] = 1
    n.data["radio_in_blackout_v396"].assign(flag)
    n.step(duration_us=TX_MAC_ACK_US+15,max_events=10000)
    assert int(n.data["overflow"].numpy()[0]) == 0
    assert int(n.data["tx_airtime"].numpy()[0,tx]) == 0
    for key, expected in (("direct_ack_end", NEVER_US), ("direct_ack_due", NEVER_US),
                          ("direct_ack_dst", -1), ("direct_ack_pid", -1)):
        a = n.data[key].numpy()[0]
        assert all(int(a[i]) == expected for i in ids), (key,a[ids])


def test_no_blackout_still_finishes_ack_normally():
    n = _source_network()
    tx = 1
    rem = 30
    ix = _seed_sidecar(n, tx=tx, remaining=rem)
    n.step(duration_us=TX_MAC_ACK_US+10,max_events=10000)
    assert int(n.data["overflow"].numpy()[0]) == 0
    # The previous tick already billed TX_MAC_ACK_US-rem. This tick bills rem.
    assert int(n.data["tx_airtime"].numpy()[0,tx]) == rem
    assert int(n.data["direct_ack_end"].numpy()[0,ix]) == NEVER_US
    assert int(n.data["direct_ack_dst"].numpy()[0,ix]) == -1
    assert int(n.data["direct_ack_pid"].numpy()[0,ix]) == -1


def test_blackout_mask_is_per_radio_and_does_not_cancel_other_nodes():
    n = _source_network()
    tx = 1
    other = 0
    ix = _seed_sidecar(n, tx=tx, remaining=30)
    flag = n.data['radio_in_blackout_v396'].numpy().copy()
    flag[0,other] = 1
    n.data['radio_in_blackout_v396'].assign(flag)
    n.step(duration_us=TX_MAC_ACK_US+10,max_events=10000)
    assert int(n.data['overflow'].numpy()[0]) == 0
    assert int(n.data['tx_airtime'].numpy()[0,tx]) == 30
    assert int(n.data['direct_ack_end'].numpy()[0,ix]) == NEVER_US
    assert int(n.data['direct_ack_dst'].numpy()[0,ix]) == -1


def test_real_world_phy_update_enters_blackout_then_aborts_ack():
    import torch
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w = make_one_hop_world_v365(envs=1, seed=44, device='cpu',
        hello_frame_bytes=82, neighbor82_v377=True,
        learned_ack_power_v392=True, horizon=12)
    n = w.network
    n.data['now'].fill_(10_000)
    n.data['rx_interf_last_us'].fill_(10_000)
    n.data['hello_due'].fill_(NEVER_US)
    n.data['source_listen_poll_due'].fill_(NEVER_US)
    ix = _seed_sidecar(n, tx=1, remaining=30)
    w.blackout_wp.assign(np.array([[0,0,5000],[0,0,5000],[0,0,5000]], dtype=np.int32))
    w._update_phy()
    assert int(n.data['radio_in_blackout_v396'].numpy()[0,1]) == 1
    n.step(duration_us=TX_MAC_ACK_US+10,max_events=10000)
    assert int(n.data['overflow'].numpy()[0]) == 0
    assert int(n.data['tx_airtime'].numpy()[0,1]) == 0
    assert int(n.data['direct_ack_dst'].numpy()[0,ix]) == -1


def test_blackout_ack_cancel_never_pops_sender_waiting_data():
    n = _source_network()
    # Construct a valid stop-and-wait state, not an already-expired queue slot.
    n.dims.decouple_wait_ack = 1
    now = int(n.data['now'].numpy()[0])
    _seed_sidecar(n, tx=1, dest=0, remaining=30)
    for name, index, value in (
        ('q_count',(0,0),1),('q_used',(0,0,0),1),
        ('q_order',(0,0,0),0),('q_pid',(0,0,0),1000),
        ('q_expiry',(0,0,0),NEVER_US),('q_type',(0,0,0),0),
        ('wait_ack_deadline',(0,0),now+2000),
        ('wait_ack_pid',(0,0),1000),
    ):
        a=n.data[name].numpy().copy()
        a[index]=value
        n.data[name].assign(a)
    flag=n.data['radio_in_blackout_v396'].numpy().copy()
    flag[0,1]=1
    n.data['radio_in_blackout_v396'].assign(flag)
    n.step(duration_us=TX_MAC_ACK_US+10,max_events=10000)
    assert int(n.data['overflow'].numpy()[0]) == 0
    assert int(n.data['q_count'].numpy()[0,0]) == 1
    assert int(n.data['q_used'].numpy()[0,0,0]) == 1
    assert int(n.data['wait_ack_pid'].numpy()[0,0]) == 1000
    assert int(n.data['stats_mac_ack'].numpy()[0]) == 0
