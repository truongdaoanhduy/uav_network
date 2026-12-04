"""The CPU environment’s actor-local communication action resolver."""
from typing import Dict, Tuple

import numpy as np


class _TransitionCommMixin:
    def _active_local_routes(self, actor_id: int) -> Dict[int, Tuple[int, int, int, int]]:
        """Read usable HELLO routes without pruning the actor's local table."""
        now_us = self.net.sim_time_us
        return {dst: entry for dst, entry in self.net.routes[actor_id].items()
                if entry[1] > 0 and entry[3] > now_us}

    def _resolve_comm_dest(self, actor_id: int, action_idx: int) -> int:
        if not (0 <= action_idx < self.disc_dim) or not (0 <= actor_id < self.actor_n):
            raise ValueError(f"Invalid comm action {action_idx} for actor {actor_id}")
        if action_idx == 0:
            return -1
        if self.cfg.comm_action_mode == "compact_3":
            if action_idx == 1:
                return self.gcs_id
            if not self.cfg.enable_peer_dissemination:
                return -1
            # action_idx == 2 (SHARE_PEERS): decentralized HELLO-route peer or nearest alive peer
            if self.cfg.compact3_decentralized_peer_select:
                best_peer = -1
                best_hops = 10**9
                for p_id, r_entry in sorted(self._active_local_routes(actor_id).items()):
                    if not (0 <= p_id < self.actor_n) or p_id == actor_id:
                        continue
                    if self.net.count_all_dirty_entries_non_oracle(actor_id, p_id) <= 0:
                        continue
                    hops = int(r_entry[1])
                    if hops < best_hops:
                        best_hops = hops
                        best_peer = p_id
                return best_peer
            best_peer = -1
            best_dist = float("inf")
            for p_id in range(self.actor_n):
                if p_id == actor_id or self.battery_j[p_id] <= 0.0:
                    continue
                if self.net.count_all_dirty_entries_non_oracle(actor_id, p_id) <= 0:
                    continue
                d = float(np.linalg.norm(self.positions[p_id, :2] - self.positions[actor_id, :2]))
                if d < best_dist:
                    best_dist = d
                    best_peer = p_id
            return best_peer
        if action_idx == self.actor_n:
            return self.gcs_id
        if not self.cfg.enable_peer_dissemination:
            return -1
        peer = action_idx - 1
        return peer + 1 if peer >= actor_id else peer
