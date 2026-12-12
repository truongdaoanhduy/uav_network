"""D4 CPU MAC/ACK reference: negative ACK, retry custody, queue bounds, RX death.

Tests the separate Python reference, not the Warp production MAC.
"""
from collections import deque
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
from zhang_xue.communication.common import (
    Packet, PKT_DATA,PKT_E2E_ACK,ST_WAIT_ACK,INF_TIME_US)


def net(queue_cap=2,coalesce=False):
    n=SevenRadioCsmaCaNetwork(num_uavs=2,grid_w=2,queue_cap=queue_cap,
                               coalesce_duplicate_queue=coalesce)
    n.hello_next_us=[INF_TIME_US]*n.radio_n
    return n


def pkt(n,pid,seq,typ=PKT_DATA,src=0,dst=2,expires=100000):
    return Packet(pkt_id=pid,episode_id=n.episode_id,pkt_type=typ,
                  app_src=src,app_dst=dst,app_seq=seq,
                  create_us=0,expire_us=expires)


def test_d4_13_invalid_e2e_acks_do_not_count_or_advance_watermark():
    n=net()
    n.radios[2].active_next_hop=0
    n._handle_rx_frame(0,2,pkt(n,101,4,PKT_E2E_ACK,2,0))
    n.e2e_pending[(0,5)]=(1,())
    n.e2e_pending_expires_us[(0,5)]=10000
    n._handle_rx_frame(0,2,pkt(n,102,5,PKT_E2E_ACK,2,0))
    n.e2e_pending[(0,6)]=(2,())
    n.e2e_pending_expires_us[(0,6)]=0
    n._handle_rx_frame(0,2,pkt(n,103,6,PKT_E2E_ACK,2,0))
    assert n.stats['e2e_ack_rx']==0
    n.e2e_pending[(0,7)]=(2,())
    n.e2e_pending_expires_us[(0,7)]=10000
    n._handle_rx_frame(0,2,pkt(n,104,7,PKT_E2E_ACK,2,0))
    assert n.stats['e2e_ack_rx']==1
    assert (0,7) not in n.e2e_pending


def _timeout_network(cap,expires,retx,old_queue=0):
    n=net(queue_cap=cap)
    r=n.radios[0]
    n.sim_time_us=0
    r.active_pkt=pkt(n,101,101,expires=expires)
    r.active_next_hop=1
    r.mac_state=ST_WAIT_ACK
    r.state_end_us=1000
    r.retx_cnt=retx
    for i in range(old_queue):
        r.queue.append(pkt(n,200+i,200+i))
    # Invalidate route so retry must reenter store-carry-forward FIFO.
    n.routes[0].clear()
    assert n.run_until_us(1000,max_events=50)
    return n


def test_d4_14_expired_wait_ack_counts_ttl_not_retry():
    n=_timeout_network(cap=2,expires=950,retx=0)
    assert n.stats['drop_ttl']==1
    assert n.stats['drop_retx']==0


def test_d4_14_route_loss_does_not_overfill_bounded_fifo():
    n=_timeout_network(cap=1,expires=100000,retx=0,old_queue=1)
    assert len(n.radios[0].queue)==1
    assert n.stats['drop_qfull']==1
    assert n.radios[0].active_pkt is None


def test_d4_14_route_loss_requeues_with_preserved_retry_budget():
    n=_timeout_network(cap=2,expires=100000,retx=0,old_queue=1)
    assert len(n.radios[0].queue)==2
    assert n.radios[0].queue[0].pkt_id==101
    assert n.radios[0].queue[0].retx_cnt==1


def test_d4_14_killing_sender_releases_all_receiver_locks():
    n=net()
    rr=n.radios[1]
    rr.rx_locked_tx=0
    rr.rx_locked_pkt=pkt(n,301,301)
    rr.rx_locked_pkt_id=301
    rr.rx_locked_is_ack=True
    rr.rx_corrupted=True
    rr.rx_sig_w=9.
    rr.rx_max_interf_w=3.
    n.set_radio_alive(0,False)
    assert rr.rx_locked_tx==-1 and rr.rx_locked_pkt is None
    assert rr.rx_locked_pkt_id==-1 and not rr.rx_locked_is_ack
    assert not rr.rx_corrupted and rr.rx_sig_w==0. and rr.rx_max_interf_w==0.


def test_d4_14_active_packet_coalesces_identical_snapshot():
    n=net(coalesce=True)
    r=n.radios[0]
    old=pkt(n,501,501)
    old.packed_entries=((0x123,0x456),)
    r.active_pkt=old
    returned=n.enqueue_app_data(0,n.gcs_id,[(0x123,0x456)])
    assert returned==501
    assert len(r.queue)==0
    assert n.e2e_pending[(0,501)]==(n.gcs_id,((0x123,0x456),))
