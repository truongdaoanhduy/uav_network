"""CPU real-network V153 regression suite; deliberately no GPU or training launch."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork
from zhang_xue.communication.common import (
    Packet, PKT_DATA, PKT_E2E_ACK, ST_DIFS, ST_SIFS_ACK,
)
from zhang_xue.communication.v153_next_hop import (
    make_decision, install_policy, disable_policy, TorchPacketHopActor,
)


def pkt(pid=1, dest=6, visited=1, kind=PKT_DATA, hop_cnt=0):
    return Packet(pkt_id=pid, episode_id=1, pkt_type=kind, app_src=0,
                  app_dst=dest, app_seq=pid, create_us=0, expire_us=10_000_000,
                  visited_mask=visited, hop_cnt=hop_cnt)


def net():
    n = SevenRadioCsmaCaNetwork(tx_power_w=0.1, noise_power_w=4.38957709293155e-13)
    pos = np.zeros((7,3), dtype=np.float64)
    pos[:6,2] = 50.
    pos[6] = (50.,50.,15.)
    n.reset(pos, episode_id=1)
    return n


def direct(n, node, nb):
    n.routes[node][nb] = (nb,1,(1 << node) | (1 << nb),10_000_000)


class TestV153(unittest.TestCase):
    def test_default_off_preserves_baseline_dv_next_hop(self):
        n = net()
        direct(n, 0, 1)
        n.routes[0][6] = (1,2,(1 << 0)|(1 << 1)|(1 << 6),10_000_000)
        self.assertEqual(n._resolve_packet_next_hop(0,pkt()),1)
        self.assertFalse(hasattr(n,"_v153_packet_policy"))

    def test_cpu_fifo_first_routable_data(self):
        n=net()
        direct(n,0,1)
        n.routes[0][6] = (1,2,0,10_000_000)
        n.radios[0].queue.extend([pkt(1),pkt(2)])
        n._try_arm_idle_radios()
        self.assertEqual(n.radios[0].active_pkt.pkt_id,1)
        self.assertEqual([p.pkt_id for p in n.radios[0].queue],[2])
        self.assertEqual(n.radios[0].active_next_hop,1)
        self.assertEqual(n.radios[0].mac_state,ST_DIFS)

    def test_no_route_head_is_skipped_not_upstream_strict_fifo(self):
        n=net()
        direct(n,0,1)
        n.routes[0][6]=(1,2,0,10_000_000)
        n.radios[0].queue.extend([pkt(1,dest=5),pkt(2)])
        n._try_arm_idle_radios()
        self.assertEqual(n.radios[0].active_pkt.pkt_id,2)
        self.assertEqual([p.pkt_id for p in n.radios[0].queue],[1])

    def test_e2e_ack_is_queued_before_data_but_mac_ack_bypasses_queue(self):
        n=net()
        direct(n,0,6)
        n.radios[0].queue.extend([pkt(1),pkt(2,kind=PKT_E2E_ACK)])
        n._try_arm_idle_radios()
        self.assertEqual(n.radios[0].active_pkt.pkt_id,2)
        n=net()
        direct(n,0,6)
        n.radios[0].queue.append(pkt(1))
        n.radios[0].ack_pend_dst=1
        n._try_arm_idle_radios()
        self.assertEqual(n.radios[0].mac_state,ST_SIFS_ACK)
        self.assertIsNone(n.radios[0].active_pkt)

    def test_learned_packet_next_hop_is_used_for_actual_mac_transmission(self):
        n=net()
        direct(n,0,1);direct(n,0,2)
        n.routes[0][6]=(2,2,0,10_000_000)  # DV default is node 2
        captured=[]
        install_policy(n,lambda d:(captured.append(d.packet_id),1)[1])
        n.radios[0].queue.append(pkt(7))
        n._try_arm_idle_radios()
        self.assertEqual(n.radios[0].active_next_hop,1)
        self.assertEqual(captured,[7])
        self.assertEqual(n._v153_stats["accepted"],1)
        self.assertEqual(n.radios[0].active_pkt.app_dst,6)  # dest unchanged

    def test_hop_mask_uses_local_hello_and_visited_filter(self):
        n=net()
        direct(n,0,1);direct(n,0,2)
        n.routes[0][6]=(2,2,0,10_000_000)
        p=pkt(9,visited=(1<<0)|(1<<1))
        d=make_decision(n,0,p)
        self.assertFalse(d.legal[1])
        self.assertTrue(d.legal[2])
        self.assertEqual(d.fallback,2)
        n.chan_gain[:]=0  # hidden true link gain must not enter packet actor
        d2=make_decision(n,0,p)
        np.testing.assert_array_equal(d.observation,d2.observation)
        np.testing.assert_array_equal(d.legal,d2.legal)

    def test_invalid_actor_action_is_rejected_and_uses_dv_fallback(self):
        n=net()
        direct(n,0,2)
        n.routes[0][6]=(2,2,0,10_000_000)
        install_policy(n,lambda d:4)
        self.assertEqual(n._resolve_packet_next_hop(0,pkt()),2)
        self.assertEqual(n._v153_stats["rejected"],1)

    def test_no_neighbor_stores_packet(self):
        n=net()
        install_policy(n,lambda d:1)
        n.radios[0].queue.append(pkt(3))
        n._try_arm_idle_radios()
        self.assertIsNone(n.radios[0].active_pkt)
        self.assertEqual(len(n.radios[0].queue),1)
        self.assertGreaterEqual(n._v153_stats["held_no_neighbor"],1)

    def test_last_hop_only_allows_final_destination(self):
        n=net()
        direct(n,0,1);direct(n,0,6)
        p=pkt(4,hop_cnt=5)
        d=make_decision(n,0,p)
        self.assertFalse(d.legal[1])
        self.assertTrue(d.legal[6])

    def test_real_cpu_relay_packet_is_enqueued_for_next_packet_hop(self):
        n=net()
        direct(n,1,6)
        install_policy(n,lambda d:6)
        origin = pkt(8)
        n.radios[0].active_next_hop=1
        n._handle_rx_frame(rx=1,prev_hop=0,pkt=origin)
        self.assertEqual(len(n.radios[1].queue),1)
        fwd=n.radios[1].queue[0]
        self.assertEqual(fwd.app_dst,6)
        self.assertEqual(fwd.hop_cnt,1)
        self.assertTrue(fwd.visited_mask & (1<<1))
        self.assertEqual(n._resolve_packet_next_hop(1,fwd),6)

    def test_actor_can_reinforce_train_and_never_sample_illegal_hop(self):
        actor=TorchPacketHopActor(n_radio=7,hidden=24,stochastic=True)
        n=net();direct(n,0,1);direct(n,0,2)
        d=make_decision(n,0,pkt())
        for i in range(16):
            self.assertIn(actor(d),[1,2])
        obs=np.stack([d.observation,d.observation])
        masks=np.stack([d.legal,d.legal])
        before=[p.detach().clone() for p in actor.model.parameters()]
        loss=actor.reinforce_update(obs,masks,[1,2],[1.,-1.])
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not actor.torch.equal(a,b) for a,b in zip(before,actor.model.parameters())))

    def test_disable_policy_returns_to_dv(self):
        n=net();direct(n,0,1);direct(n,0,2);n.routes[0][6]=(2,2,0,10_000_000)
        install_policy(n,lambda d:1)
        self.assertEqual(n._resolve_packet_next_hop(0,pkt()),1)
        disable_policy(n)
        self.assertEqual(n._resolve_packet_next_hop(0,pkt()),2)


if __name__=="__main__":
    unittest.main()
