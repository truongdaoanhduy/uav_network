"""Read-only pre-reset Fig.10 GCS snapshot; no changes to frozen V419 mission.

This hook executes synchronously in the exact Warp stream before the original
world.auto_reset_gpu(). The GCS DS map is recomputed with the canonical V404
symmetric-FP32 receiver-6 fusion, not inferred from information-gain rewards.
Only 400 AoI cells are summed, matching the V419 20x20 DS grid.
"""
from __future__ import annotations

import torch
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

if HAS_WARP:
    from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404
    from zhang_xue.gpu.gcs_packet_liveness_v414 import count_live_gcs_v414

    @wp.kernel
    def _capture_fig10_pre_reset_v419(
        net: NetworkBuffersV67,
        done: wp.array(dtype=wp.uint8),
        ep_step: wp.array(dtype=wp.int32),
        truth: wp.array2d(dtype=wp.uint8),
        confirmed: wp.array2d(dtype=wp.uint8),
        out_tp: wp.array(dtype=wp.float32),
        out_u: wp.array(dtype=wp.float32),
        logm: float,
        eta: float,
        raw_count: int,
        zhang_max: int,
    ):
        e = wp.tid()
        out_tp[e] = 0.0
        out_u[e] = 0.0
        if done[e] == wp.uint8(0):
            return
        count = float(0.0)
        uncertainty = float(0.0)
        for c in range(400):
            if truth[e,c] != wp.uint8(0) and confirmed[e,c] != wp.uint8(0):
                count += 1.0
            m = _fuse_uq88_fp32_v404(net, e, 6, c, int(ep_step[e]),
                                      logm, eta, raw_count, zhang_max)
            uncertainty += m[2]
        out_tp[e] = count
        out_u[e] = uncertainty


if HAS_WARP:
    @wp.kernel
    def _capture_gcs_network_pre_reset_v419(
        net: NetworkBuffersV67,
        done: wp.array(dtype=wp.uint8),
        out: wp.array2d(dtype=wp.int64),
    ):
        e = wp.tid()
        for j in range(7):
            out[e, j] = wp.int64(-1)
        if done[e] == wp.uint8(0):
            return
        out[e, 0] = wp.int64(net.pdr_gcs_offered[e])
        out[e, 1] = wp.int64(net.pdr_gcs_received[e])
        out[e, 2] = net.stats_gcs_delivery_delay_us_v312[e]
        out[e, 5] = wp.int64(net.pdr_cohort_v308_enabled[e])
        out[e, 6] = wp.int64(net.stats_gcs[e])
        invalid = int(0)
        pending = int(0)
        now = int(net.now[e])
        for u in range(6):
            if net.pdr_invalid[e, u] != wp.uint8(0):
                invalid = 1
            for k in range(net.pdr_seq_v308.shape[2]):
                if net.pdr_seq_v308[e, u, k] > 0 and net.pdr_expiry_v308[e, u, k] > now:
                    pending += 1
        # Neighbor82: an already-expired cohort still in a live source/relay
        # queue is censored until the last in-flight copy resolves. Match the
        # authoritative V414 liveness reader, not merely (expiry > now).
        # Exact expired-but-still-live cohort scan, matching V414 liveness.
        # Only terminal worlds execute this nested scan.
        extra = int(0)
        for src in range(6):
            for idx in range(net.pdr_seq_v308.shape[2]):
                seq = net.pdr_seq_v308[e,src,idx]
                if seq <= 0 or net.pdr_expiry_v308[e,src,idx] > now:
                    continue
                found = int(0)
                for radio in range(6):
                    if net.radio_alive[e,radio] == wp.uint8(0):
                        continue
                    for slot in range(net.q_used.shape[2]):
                        if (net.q_used[e,radio,slot] == wp.uint8(0)
                            or int(net.q_type[e,radio,slot]) != 0
                            or int(net.q_src[e,radio,slot]) != src
                            or int(net.q_dst[e,radio,slot]) != 6
                            or net.q_seq[e,radio,slot] != seq):
                            continue
                        inflight = (int(net.state[e,radio]) == 3
                            and int(net.active_slot[e,radio]) == slot
                            and net.deadline[e,radio] > now)
                        if net.q_expiry[e,radio,slot] > now or inflight:
                            found = 1
                            break
                    if found != 0:
                        break
                extra += found
        pending += extra
        out[e, 3] = wp.int64(pending)
        out[e, 4] = wp.int64(invalid)


class Fig10PreResetCapture:
    """Wrap world.auto_reset_gpu; the original method still runs once per step."""

    def __init__(self, env):
        if not HAS_WARP:
            raise RuntimeError('Fig10 GCS snapshot requires NVIDIA Warp')
        world = env.world
        if (env.reward_mode != 'gcs_c3_strict_v401'
                or world.logmf != world.logme
                or int(world.network.dims.num_cells) != 400):
            raise ValueError('Fig10 requires symmetric FP32 20x20 GCS C3 world')
        method = getattr(world, 'auto_reset_gpu', None)
        if not callable(method):
            raise RuntimeError('Fig10 pre-reset snapshot requires auto_reset_gpu')
        self.world = world
        self.original_auto_reset = method
        self.true_targets = wp.zeros(world.envs, dtype=wp.float32, device=world.device)
        self.uncertainty_sum = wp.zeros(world.envs, dtype=wp.float32, device=world.device)
        # [PDR-offered, on-time PDR-received, all unique GCS delivery delay us,
        #  pending, cohort invalid, cohort enabled, unique actual GCS arrivals]
        # Use int64: packet/time counters cannot safely round-trip float32.
        self.network_snapshot = wp.zeros((world.envs, 7), dtype=wp.int64, device=world.device)
        self.call_count = 0
        self._wrapped = self._capture_then_reset
        world.auto_reset_gpu = self._wrapped

    def _capture_then_reset(self):
        w = self.world
        b = w.buffers
        tp = b['gcs_tp_active'] if w.params.enable_tp_unlatch else b['gcs_tp']
        w._launch(_capture_fig10_pre_reset_v419, int(w.envs), [
            w.network.state, b['done'], b['episode_step'], b['truth'], tp,
            self.true_targets, self.uncertainty_sum,
            float(w.logmf), float(w.params.ds_aoi_eta),
            int(w.params.static_raw_count), int(w.params.zhang_max_fusion_v364),
        ])
        w._launch(_capture_gcs_network_pre_reset_v419, int(w.envs), [
            w.network.state, b['done'], self.network_snapshot,
        ])
        self.call_count += 1
        return self.original_auto_reset()

    def snapshot_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Device views valid until the next env.step(); consume immediately."""
        return wp.to_torch(self.true_targets), wp.to_torch(self.uncertainty_sum)

    def network_snapshot_tensor(self) -> torch.Tensor:
        """Int64 device snapshot: consumed before next environment step."""
        return wp.to_torch(self.network_snapshot)

    def uninstall(self):
        if getattr(self.world, 'auto_reset_gpu', None) is self._wrapped:
            self.world.auto_reset_gpu = self.original_auto_reset
