"""V264: independent CPU protocol agrees with Warp fail-closed HELLO/ACK semantics."""
from __future__ import annotations

from zhang_xue.communication.common import PKT_E2E_ACK, PKT_HELLO_DV, Packet
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork


def _net():
    return SevenRadioCsmaCaNetwork(
        num_uavs=6, buildings=[], blackout_centers=[], obs_schema_v2=True,
    )


def _packet(net, kind, sender, destination, *, pid, seq=1001, dv_table=None):
    return Packet(
        pkt_id=pid, episode_id=net.episode_id, pkt_type=kind,
        app_src=sender, app_dst=destination, app_seq=seq,
        create_us=net.sim_time_us, expire_us=net.sim_time_us+1_000_000,
        dv_table=dv_table,
    )


def test_cpu_hello_revokes_overlong_path_from_its_current_next_hop():
    net=_net()
    net.routes[0][6]=(1,2,(1<<0)|(1<<1)|(1<<6),net.sim_time_us+1_000_000)
    pkt=_packet(net,PKT_HELLO_DV,1,6,pid=901,seq=0,
                dv_table={6:(6,(1<<1)|(1<<2))})
    net._handle_rx_frame(0,1,pkt)
    assert 6 not in net.routes[0], "CPU path-vector retained over-limit hop route"


def test_cpu_e2e_ack_from_wrong_destination_never_clears_pending():
    net=_net()
    net.e2e_pending[(0,1001)]=(6,tuple())
    net.e2e_pending_expires_us[(0,1001)]=net.sim_time_us+1_000_000
    net.radios[2].active_next_hop=0
    bad=_packet(net,PKT_E2E_ACK,2,0,pid=902)
    net._handle_rx_frame(0,2,bad)
    assert net.e2e_pending.get((0,1001))==(6,tuple())
    net.radios[6].active_next_hop=0
    good=_packet(net,PKT_E2E_ACK,6,0,pid=903)
    net._handle_rx_frame(0,6,good)
    assert (0,1001) not in net.e2e_pending
