"""V153 opt-in real per-packet next-hop router; CPU only.

Only DATA packets addressed to the GCS are routed by the policy.
No policy attached: exact legacy HELLO/DV behavior. No Warp support.
The masked actor is trainable, but not a validated end-to-end trainer.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .common import PKT_DATA, GCS_POS_M, Packet, PACKET_TTL_US, ROUTE_TTL_US

GLOBAL_FEATURES = 7
NEIGHBOR_FEATURES = 5

@dataclass(frozen=True)
class HopDecision:
    observation: np.ndarray
    legal: np.ndarray
    packet_id: int
    current_node: int
    fallback: int

def make_decision(net, node: int, packet: Packet) -> HopDecision:
    if not (0 <= node < net.actor_n and packet.pkt_type == PKT_DATA
            and packet.app_dst == net.gcs_id):
        raise ValueError("V153 only supports UAV DATA -> GCS")
    net._prune_expired_routes(node)
    legal = np.zeros(net.radio_n, dtype=bool)
    for nb, (nh, hops, _mask, exp) in net.routes[node].items():
        if not (0 <= nb < net.radio_n) or nb == node or nh != nb or hops != 1:
            continue  # Local HELLO-neighbor evidence; no oracle channel matrix
        if exp <= net.sim_time_us or packet.visited_mask & (1 << nb):
            continue
        if packet.hop_cnt >= net.radio_n - 1:
            continue
        if packet.hop_cnt >= net.radio_n - 2 and nb != packet.app_dst:
            continue
        legal[nb] = True
    dv = net._lookup_next_hop(node, packet.app_dst)
    if not (0 <= dv < net.radio_n and legal[dv]):
        dv = -1
    x = np.zeros(GLOBAL_FEATURES + NEIGHBOR_FEATURES * net.radio_n, dtype=np.float32)
    scale = max(1, net.radio_n - 1)
    remaining = max(0, int(packet.expire_us) - int(net.sim_time_us))
    age = max(0, int(net.sim_time_us) - int(packet.create_us))
    gcs_route = net.routes[node].get(net.gcs_id, (-1, net.radio_n, 0, 0))
    x[:GLOBAL_FEATURES] = (
        node / scale, packet.app_dst / scale,
        min(1.0, remaining / PACKET_TTL_US),
        min(1.0, age / PACKET_TTL_US),
        min(1.0, len(packet.packed_entries) / 62.0),
        min(1.0, packet.hop_cnt / scale),
        min(1.0, gcs_route[1] / net.radio_n),
    )
    self_xy = np.asarray(net.positions[node, :2], dtype=np.float64)
    for nb in range(net.radio_n):
        k = GLOBAL_FEATURES + NEIGHBOR_FEATURES * nb
        x[k] = float(legal[nb])
        if nb in net.routes[node]:
            x[k + 1] = float(np.clip(
                (net.routes[node][nb][3] - net.sim_time_us) / ROUTE_TTL_US, 0.0, 1.0))
        peer_xy = None
        if nb == net.gcs_id:
            peer_xy = tuple(float(v) for v in net.positions[net.gcs_id, :2])  # configured fixed GCS, not peer oracle state
        elif nb != node and nb < net.actor_n and net.hello_rx_at_us[node, nb] >= 0:
            peer_xy = net.hello_rx_pose[node, nb, :2]  # locally received HELLO
        if peer_xy is not None:
            delta = np.asarray(peer_xy, dtype=np.float64) - self_xy
            x[k + 2] = float(np.clip(delta[0] / 1000.0, -1., 1.))
            x[k + 3] = float(np.clip(delta[1] / 1000.0, -1., 1.))
            x[k + 4] = 1.
    if not np.isfinite(x).all():
        raise RuntimeError("Non-finite packet routing features")
    return HopDecision(x, legal, packet.pkt_id, node, dv)

def install_policy(env_or_net, policy: Callable[[HopDecision], int]) -> None:
    """User opt-in to CPU networking. Does not alter V103 or XY policy."""
    net = getattr(env_or_net, "net", env_or_net)
    if not callable(policy) or not hasattr(net, "_lookup_next_hop"):
        raise TypeError("Expected callable policy and CPU SevenRadioCsmaCaNetwork")
    net._v153_packet_policy = policy
    net._v153_stats_episode = None

def disable_policy(env_or_net) -> None:
    net = getattr(env_or_net, "net", env_or_net)
    if hasattr(net, "_v153_packet_policy"):
        del net._v153_packet_policy

def select_next_hop(net, node: int, packet: Packet) -> int:
    policy = getattr(net, "_v153_packet_policy", None)
    if policy is None or packet.pkt_type != PKT_DATA or packet.app_dst != net.gcs_id:
        return net._lookup_next_hop(node, packet.app_dst)
    if getattr(net, "_v153_stats_episode", None) != net.episode_id:
        net._v153_stats_episode = net.episode_id
        net._v153_stats = dict(decisions=0, accepted=0, rejected=0, held_no_neighbor=0)
    decision = make_decision(net, node, packet)
    if not decision.legal.any():
        net._v153_stats["held_no_neighbor"] += 1
        return -1
    choice = policy(decision)
    net._v153_stats["decisions"] += 1
    if isinstance(choice, (int, np.integer)) and not isinstance(choice, (bool, np.bool_)):
        i = int(choice)
        if 0 <= i < net.radio_n and decision.legal[i]:
            net._v153_stats["accepted"] += 1
            return i
    net._v153_stats["rejected"] += 1
    # Explicitly-counted DV fallback; cannot inject illegal radio action.
    return decision.fallback

class TorchPacketHopActor:
    """Discrete masked policy-gradient actor; training returns external per-hop rewards."""
    def __init__(self, n_radio: int = 7, hidden: int = 128,
                 lr: float = 3e-4, device: str = "cpu", stochastic: bool = False):
        import torch
        self.torch = torch
        self.n_radio = int(n_radio)
        self.device = device
        self.stochastic = bool(stochastic)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(GLOBAL_FEATURES + NEIGHBOR_FEATURES * n_radio, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_radio)).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def logits(self, obs, legal):
        t = self.torch
        obs = t.as_tensor(obs, dtype=t.float32, device=self.device)
        legal = t.as_tensor(legal, dtype=t.bool, device=self.device)
        if not bool(legal.any(dim=-1).all()):
            raise ValueError("Policy has no legal action")
        return self.model(obs).masked_fill(~legal, -1e9)

    def __call__(self, d: HopDecision) -> int:
        with self.torch.no_grad():
            z = self.logits(d.observation, d.legal)
            return int((self.torch.distributions.Categorical(logits=z).sample()
                        if self.stochastic else z.argmax()).item())

    def reinforce_update(self, observations, masks, actions, returns) -> float:
        """Updates policy when externally attributed packet-hop returns are available."""
        t = self.torch
        obs = t.as_tensor(np.asarray(observations, dtype=np.float32), device=self.device)
        mask = t.as_tensor(np.asarray(masks, dtype=bool), device=self.device)
        acts = t.as_tensor(np.asarray(actions, dtype=np.int64), device=self.device)
        rew = t.as_tensor(np.asarray(returns, dtype=np.float32), device=self.device)
        if obs.ndim != 2 or obs.shape[1] != GLOBAL_FEATURES + NEIGHBOR_FEATURES * self.n_radio:
            raise ValueError("Expected [batch, feature_dim]")
        if mask.shape != (len(obs), self.n_radio) or acts.shape != (len(obs),) or rew.shape != (len(obs),):
            raise ValueError("Bad policy gradient batch dimensions")
        if not bool(mask.gather(1, acts[:, None]).all()) or not bool(t.isfinite(rew).all()):
            raise ValueError("Illegal training next-hop or nonfinite return")
        lp = t.distributions.Categorical(logits=self.logits(obs, mask)).log_prob(acts)
        loss = -(lp * (rew - rew.mean()).detach()).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().item())

    def save(self, path):
        self.torch.save(dict(model=self.model.state_dict(), n_radio=self.n_radio), path)
