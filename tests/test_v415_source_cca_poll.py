"""Pinned UavNetSim wait_idle_channel polls busy entry every SLOT_DURATION."""
from zhang_xue.gpu.network_view_v418_barrier5_start_tx_v395 import NV418_barrier5_start_tx_v395_0,NV418_barrier5_start_tx_v395_1,NV418_barrier5_start_tx_v395_2,NV418_barrier5_start_tx_v395_3,NV418_barrier5_start_tx_v395_4
from zhang_xue.gpu.network_view_v418_prepare_starts_v93 import NV418_prepare_starts_v93_0,NV418_prepare_starts_v93_1,NV418_prepare_starts_v93_2
from zhang_xue.gpu.network_view_v418_arm_idle_v67 import NV418_arm_idle_v67_0,NV418_arm_idle_v67_1,NV418_arm_idle_v67_2
from zhang_xue.gpu.network_view_v418_barrier2_listen_polls_v395 import NV418_barrier2_listen_polls_v395_0,NV418_barrier2_listen_polls_v395_1
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, NEVER_US, ST_IDLE, ST_TX, ST_DIFS, ST_BACKOFF)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.event_queue_v383 import _arm_idle_v67
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93
from zhang_xue.gpu.kernels.event_phases_v395 import (
    _barrier2_listen_polls_v395, _barrier5_start_tx_v395)


@wp.kernel
def arm(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline), d, 0, 0, t, .1, 1.e-11)


@wp.kernel
def poll_and_arm(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _barrier2_listen_polls_v395(NV418_barrier2_listen_polls_v395_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_barrier2_listen_polls_v395_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_listen_poll_due=s.source_listen_poll_due,state=s.state), d, 0, t, .1, 1.e-11)
    _arm_idle_v67(NV418_arm_idle_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_arm_idle_v67_1(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry),NV418_arm_idle_v67_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl,wait_ack_deadline=s.wait_ack_deadline), d, 0, 0, t, .1, 1.e-11)


@wp.kernel
def expired_busy_backoff(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _barrier5_start_tx_v395(NV418_barrier5_start_tx_v395_0(ack_dst=s.ack_dst,ack_pid=s.ack_pid,ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power),NV418_barrier5_start_tx_v395_1(frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq,hello_offer_pose=s.hello_offer_pose,hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries),NV418_barrier5_start_tx_v395_2(pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries),NV418_barrier5_start_tx_v395_3(route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count),NV418_barrier5_start_tx_v395_4(source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state,stats_drop=s.stats_drop,stats_retransmit_started_v393=s.stats_retransmit_started_v393,stats_ttl=s.stats_ttl,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current), d, 0, t, .1, 1.e-11, 4.39e-13, 1., wp.uint32(0))


@wp.kernel
def finish_difs(s: NetworkBuffersV67, d: SimDimsV67, t: int):
    _prepare_starts_v93(NV418_prepare_starts_v93_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_pending=s.hello_pending,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry),NV418_prepare_starts_v93_1(pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,rng=s.rng,route_expiry=s.route_expiry),NV418_prepare_starts_v93_2(route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,state=s.state,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl), d, 0, t, .1, 1.e-11)


def setval(n, key, idx, val):
    a = n.data[key].numpy().copy()
    a[idx] = val
    n.data[key].assign(a)


def network(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    n = WarpCompressedRadioNetworkV67(1, num_uavs=1, grid_w=2,
        device=device, q_cap=16, routing_profile='neighbor82',
        neighbor82_v377=True, enable_peer_telemetry=True)
    n.data['now'].fill_(1_000_000)
    n.data['source_listen_poll_due'].fill_(NEVER_US)
    n.data['hello_due'].fill_(NEVER_US)
    n.data['radio_in_blackout_v396'].zero_()
    setval(n, 'hello_pending', (0, 0), 1)
    setval(n, 'state', (0, 1), ST_TX)
    setval(n, 'gain', (0, 1, 0), 1.e-3)
    setval(n, 'dsdv_feed_poll_phase', (0, 0), 0)
    return n


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_busy_admission_waits_on_source_poll_grid_after_channel_frees(device):
    n = network(device)
    t = 1_000_000
    rng = n.data['rng'].numpy().copy()
    wp.launch(arm, 1, [n.state, n.dims, t], device=device)
    # feed_packet's next 10us admission; then busy polling every 20us.
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + 10
    wp.launch(poll_and_arm, 1, [n.state, n.dims, t + 10], device=device)
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + 30
    setval(n, 'state', (0, 1), ST_IDLE)  # channel frees at 17us
    wp.launch(arm, 1, [n.state, n.dims, t + 17], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_IDLE
    wp.launch(poll_and_arm, 1, [n.state, n.dims, t + 30], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_DIFS
    assert int(n.data['deadline'].numpy()[0, 0]) == t + 30 + n.dims.difs_us
    np.testing.assert_array_equal(n.data['rng'].numpy(), rng)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_busy_backoff_at_zero_preserves_same_owner_without_redraw(device):
    n = network(device)
    t = 1_000_000
    setval(n, 'state', (0, 0), ST_BACKOFF)
    setval(n, 'deadline', (0, 0), t)
    setval(n, 'backoff_rem', (0, n.dims.n_radio), -1)
    wp.launch(expired_busy_backoff, 1, [n.state, n.dims, t], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_IDLE
    assert int(n.data['frozen'].numpy()[0, 0]) == 1
    assert int(n.data['backoff_rem'].numpy()[0, 0]) == 0
    assert int(n.data['backoff_rem'].numpy()[0, n.dims.n_radio]) == -1
    assert int(n.data['source_listen_poll_due'].numpy()[0, n.dims.n_radio]) == t + n.dims.slot_us
    before = n.data['rng'].numpy().copy()
    setval(n, 'state', (0, 1), ST_IDLE)
    resume = t + n.dims.slot_us
    wp.launch(poll_and_arm, 1, [n.state, n.dims, resume], device=device)
    wp.launch(finish_difs, 1, [n.state, n.dims, resume+n.dims.difs_us], device=device)
    assert int(n.data['state'].numpy()[0, 0]) == ST_BACKOFF
    assert int(n.data['deadline'].numpy()[0, 0]) == resume+n.dims.difs_us
    np.testing.assert_array_equal(n.data['rng'].numpy(), before)
