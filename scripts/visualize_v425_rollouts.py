#!/usr/bin/env python3
"""Render real NVIDIA Warp rollout MP4 videos for the 5 V425 best checkpoints.

Downloads verified best checkpoints (SHA-256 checked) from HuggingFace
(default: duy95/uav_v425_baselines), runs deterministic evaluation rollouts
inside the authentic NVIDIA Warp FP32 simulator (make_world_v424) on an
identical held-out world seed, and exports one H.264 MP4 per algorithm plus
a 5-algorithm final-frame comparison PNG and JSON provenance manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "research" / "zhang_xue" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines_clean.runtime_v424 import close_world_v424, make_world_v424
from baselines_clean.unified_e2e_agents_v414 import agent_act
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.v419_actor_bank import sha256_file
from scripts.eval_pool4000.worker_v424 import build_model
from scripts.gpu.one_hop_checkpoint_v383 import source_digest
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

if HAS_WARP:
    from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404

    @wp.kernel
    def _extract_gcs_u_map_v425(
        net: NetworkBuffersV67,
        ep_step: wp.array(dtype=wp.int32),
        out_u: wp.array(dtype=wp.float32),
        logm: float,
        eta: float,
        raw_count: int,
        zhang_max: int,
    ):
        c = wp.tid()
        m = _fuse_uq88_fp32_v404(net, 0, 6, c, int(ep_step[0]), logm, eta, raw_count, zhang_max)
        out_u[c] = m[2]

DEFAULT_ALGOS = ("matd3", "masac", "maddpg", "facmac", "mappo")
UAV_COLORS = ("#38bdf8", "#f472b6", "#facc15", "#a78bfa", "#fb923c", "#2dd4bf")
ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg not found; install ffmpeg or imageio-ffmpeg") from exc


def _hf_download_run(repo_id: str, algo: str, seed_tag: int, cache_dir: Path) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    run_prefix = f"runs/v425_h200_ep40k_s50_st4_{algo}_seed{seed_tag}"
    token = os.environ.get("HF_TOKEN") or None

    def _get(rel: str) -> Path:
        return Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset",
            filename=f"{run_prefix}/{rel}", local_dir=str(cache_dir), token=token,
        ))

    contract = json.loads(_get("eval_pool4000/v424_runtime_contract.json").read_text(encoding="utf-8"))
    best_val = json.loads(_get("eval_pool4000/best_validation.json").read_text(encoding="utf-8"))
    heldout_raw = json.loads(_get("eval_pool4000/heldout_test.json").read_text(encoding="utf-8"))
    heldout_metrics = {
        k: v for k, v in (heldout_raw.get("metrics") or {}).items()
        if not isinstance(v, (list, dict))
    }
    best_step = int(best_val["best_actor_step"])
    ckpt_p = _get(f"ckpt/actor_bank/actor_step{best_step:08d}.pt")
    actual_sha = sha256_file(ckpt_p)
    expected_sha = str(best_val.get("best_actor_sha256") or "")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"{algo}: SHA256 mismatch ({actual_sha} != {expected_sha})")
    w_dig = contract.get("world_contract", {}).get("source_digest")
    if w_dig and w_dig != source_digest():
        raise ValueError(f"{algo}: Warp physics source digest mismatch ({w_dig} != {source_digest()})")
    return {
        "algo": algo, "contract": contract, "best_val": best_val, "heldout": heldout_metrics,
        "best_step": best_step, "ckpt_path": ckpt_p, "ckpt_sha256": actual_sha,
    }


def _load_actor(bundle: Dict[str, Any], device: torch.device):
    model = build_model(bundle["contract"], device)
    payload = torch.load(bundle["ckpt_path"], map_location="cpu", weights_only=True)
    model.actor.load_state_dict(payload["actor_state"], strict=True)
    model.eval()
    return model


def _extract_static_scene(env) -> Dict[str, Any]:
    w = env.world
    buildings = [
        (float(r[0]), float(r[1]), float(r[2]), abs(float(r[3])) if float(r[3]) < 0.0 else float(r[2]), float(r[4]))
        for r in w.build_wp.numpy()
    ]
    blackouts = [((float(r[0]) + 0.5) * 50.0, (float(r[1]) + 0.5) * 50.0, float(r[2])) for r in w.blackout_wp.numpy()]
    t_idx = np.where(w.buffers["truth"].numpy()[0].astype(np.uint8) > 0)[0]
    targets_xy = np.stack([(t_idx % 20 + 0.5) * 50.0, (t_idx // 20 + 0.5) * 50.0], axis=1)
    return {
        "buildings": buildings, "blackouts": blackouts, "truth_indices": t_idx,
        "targets_xy": targets_xy, "fov_radius_m": float(w.params.fov_radius_m), "uav_alt_m": float(w.params.uav_alt_m),
    }


def _run_warp_rollout(bundle: Dict[str, Any], eval_seed: int, device: torch.device, max_steps: int) -> Dict[str, Any]:
    configure_strict_fp32()
    horizon = int(bundle["contract"].get("horizon", 200))
    steps = min(horizon, max_steps) if max_steps > 0 else horizon
    sc = bundle["contract"].get("scenario_contract") or {}
    env = make_world_v424(
        num_envs=1, horizon=horizon, device=device, seed=eval_seed,
        battery_drain_enabled=bool(sc.get("battery_drain_enabled", False)),
        continuous_aoi_penalty_w=float(sc.get("continuous_aoi_penalty_w", 0.0)),
        lambda_b=float(sc.get("lambda_b", 0.0)), w_aoi=float(sc.get("w_aoi", 0.0)),
    )
    try:
        model = _load_actor(bundle, device)
        obs = env.reset(seed=eval_seed)
        w = env.world
        scene = _extract_static_scene(env)
        wp_u_buf = wp.zeros(400, dtype=wp.float32, device=w.device)
        frames: List[Dict[str, Any]] = []
        cum_ret, cum_gcs_tx = 0.0, 0

        def _snap(step_i: int, dest_arr: np.ndarray, gcs_off: int, gcs_rx: int, done_flag: bool):
            w._launch(_extract_gcs_u_map_v425, 400, [
                w.network.state, w.buffers["episode_step"], wp_u_buf,
                float(w.logmf), float(w.params.ds_aoi_eta),
                int(w.params.static_raw_count), int(w.params.zhang_max_fusion_v364),
            ])
            gcs_u = wp_u_buf.numpy().reshape(20, 20).copy()
            tp_key = "gcs_tp_active" if w.params.enable_tp_unlatch else "gcs_tp"
            confirmed_mask = w.buffers[tp_key].numpy()[0][scene["truth_indices"]] > 0
            return {
                "step": step_i, "pos_xy": w.buffers["pos_xy"].numpy()[0].copy(), "gcs_u": gcs_u,
                "confirmed_mask": confirmed_mask, "confirmed_count": int(confirmed_mask.sum()),
                "unc_sum": float(gcs_u.sum()), "cum_return": float(cum_ret),
                "safety_viol": int(w.buffers["zhang_violations"].numpy()[0].sum()),
                "dest": dest_arr.copy(), "gcs_tx_cum": int(cum_gcs_tx),
                "gcs_offered": int(gcs_off), "gcs_received": int(gcs_rx), "done": bool(done_flag),
            }

        frames.append(_snap(0, np.full((6,), -1, dtype=np.int32), 0, 0, False))
        active = True
        for t in range(1, steps + 1):
            if active:
                with torch.no_grad():
                    cont, disc = agent_act(model, obs, deterministic=True)
                _, reward, _term, _trunc, done, info = env.step(cont, disc, auto_reset=False)
                cum_ret += float(reward[0].item())
                cum_gcs_tx += int(round(float(info["gcs_tx_count"][0].item())))
                dest = w.network._dest_buf.numpy()[0].astype(np.int32)
                g_off = int(round(float(info["gcs_offered"][0].item())))
                g_rx = int(round(float(info["gcs_received"][0].item())))
                active = not bool(done[0].item())
                obs = info["reset_obs"]
            else:
                dest = np.full((6,), -1, dtype=np.int32)
                g_off, g_rx = frames[-1]["gcs_offered"], frames[-1]["gcs_received"]
            frames.append(_snap(t, dest, g_off, g_rx, not active))
        return {"scene": scene, "frames": frames, "horizon": steps}
    finally:
        close_world_v424(env)


def _building_faces(cx: float, cy: float, hx: float, hy: float, h: float):
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    return [
        [(x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h)],
        [(x1, y0, 0), (x1, y1, 0), (x1, y1, h), (x1, y0, h)],
        [(x1, y1, 0), (x0, y1, 0), (x0, y1, h), (x1, y1, h)],
        [(x0, y1, 0), (x0, y0, 0), (x0, y0, h), (x0, y1, h)],
        [(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)],
    ]


def _render_algo_video(
    bundle: Dict[str, Any], rollout: Dict[str, Any], eval_seed: int, out_mp4: Path, fps: int, dpi: int
) -> None:
    ffmpeg = _find_ffmpeg()
    scene, frames, algo = rollout["scene"], rollout["frames"], bundle["algo"]
    label = ALGO_LABELS.get(algo, algo.upper())
    ho = bundle["heldout"]
    test_str = (
        f"Test4000 Ref: Ret {ho.get('mean_episode_return', 0):+.1f} | "
        f"Tgt {ho.get('mean_gcs_true_targets', 0):.2f}/25 | "
        f"Unc {ho.get('mean_gcs_uncertainty_sum', 0):.1f} | "
        f"PDR {ho.get('gcs_matured_pdr_pct', 0):.1f}%"
    )
    fov_r, z_uav = scene["fov_radius_m"], scene["uav_alt_m"]
    theta = np.linspace(0.0, 2.0 * np.pi, 32)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    fig = plt.figure(figsize=(14.4, 7.2), dpi=dpi, facecolor="#0b1120")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.25, 0.85],
                          left=0.03, right=0.98, top=0.89, bottom=0.07, wspace=0.14, hspace=0.28)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0f172a")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#0f172a")
    ax_m = fig.add_subplot(gs[1, 1], facecolor="#0f172a")
    ax_m2 = ax_m.twinx()

    ax3d.set_xlim(0, 1000); ax3d.set_ylim(0, 1000); ax3d.set_zlim(0, 140)
    ax3d.set_xlabel("X (m)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.set_ylabel("Y (m)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.set_zlabel("Z (m)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.tick_params(colors="#94a3b8", labelsize=7)
    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.set_facecolor((0.06, 0.09, 0.16, 0.9)); pane.set_edgecolor("#1e293b")
    all_faces = [f for b in scene["buildings"] for f in _building_faces(*b)]
    ax3d.add_collection3d(Poly3DCollection(all_faces, facecolors="#334155", edgecolors="#64748b", lw=0.45, alpha=0.55))
    for bx, by, br in scene["blackouts"]:
        ax3d.plot(bx + br * cos_t, by + br * sin_t, np.zeros_like(theta), color="#ef4444", lw=1.1, ls="--", alpha=0.75)
    ax3d.scatter([0.0], [0.0], [4.0], color="#facc15", marker="D", s=85, edgecolors="#ffffff", lw=0.8, zorder=10)
    ax3d.text(18, 18, 18, "GCS", color="#facc15", fontsize=8.5, fontweight="bold")
    ax3d.set_title("3D NVIDIA Warp Tactical Arena (6 UAVs, 15 Buildings, 5 Blackouts, 25 Targets)",
                   color="#e2e8f0", fontsize=9.5, fontweight="bold", pad=4)

    im_u = ax2d.imshow(frames[0]["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000],
                       cmap="viridis_r", vmin=0.0, vmax=1.0, aspect="equal", alpha=0.92)
    cbar = fig.colorbar(im_u, ax=ax2d, fraction=0.044, pad=0.02)
    cbar.set_label("GCS Uncertainty u", color="#cbd5e1", fontsize=7.5)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7)
    for cx, cy, hx, hy, _ in scene["buildings"]:
        ax2d.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#1e293b", ec="#94a3b8", lw=0.6, alpha=0.85))
    for bx, by, br in scene["blackouts"]:
        ax2d.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#fca5a5", lw=0.9, ls="--", alpha=0.16))
    ax2d.scatter([0.0], [0.0], color="#facc15", marker="D", s=55, edgecolors="#fff", lw=0.7, zorder=8)
    ax2d.set_xlim(0, 1000); ax2d.set_ylim(0, 1000); ax2d.tick_params(colors="#94a3b8", labelsize=7)
    ax2d.set_title("2D GCS Dempster-Shafer Uncertainty Map & Confirmed Targets",
                   color="#e2e8f0", fontsize=9, fontweight="bold", pad=4)

    n_steps = len(frames) - 1
    ax_m.set_xlim(0, max(1, n_steps)); ax_m.set_ylim(0, 26); ax_m2.set_ylim(0, 410)
    ax_m.set_xlabel("Warp Step t (dt = 1.0 s)", color="#cbd5e1", fontsize=8)
    ax_m.set_ylabel("Confirmed Targets", color="#4ade80", fontsize=8)
    ax_m2.set_ylabel("GCS Uncertainty Sum", color="#38bdf8", fontsize=8)
    ax_m.tick_params(colors="#94a3b8", labelsize=7); ax_m2.tick_params(axis="y", colors="#38bdf8", labelsize=7)
    ax_m.grid(color="#1e293b", lw=0.6, ls="--")
    for sp in (*ax_m.spines.values(), *ax_m2.spines.values()):
        sp.set_color("#334155")
    line_tgt, = ax_m.plot([], [], color="#4ade80", lw=2.0)
    line_unc, = ax_m2.plot([], [], color="#38bdf8", lw=1.8, ls="-.")
    ax_m.set_title("Live Rollout Telemetry (Deterministic Best Actor)", color="#e2e8f0", fontsize=9, fontweight="bold", pad=4)

    fig.suptitle(
        f"NVIDIA Warp MARL Rollout Verification  |  {label}  "
        f"(Best Step {bundle['best_step']}  •  SHA256 {bundle['ckpt_sha256'][:12]}  •  Seed {eval_seed})",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.968,
    )
    hud_text = fig.text(0.5, 0.922, "", color="#cbd5e1", fontsize=8.8, ha="center",
                        bbox=dict(boxstyle="round,pad=0.28", facecolor="#1e293b", edgecolor="#334155"))
    fig.text(0.5, 0.015, f"{test_str}   |   Physics Contract Digest: {source_digest()}",
             color="#94a3b8", fontsize=7.8, ha="center")

    txy = scene["targets_xy"]
    sc3_un = ax3d.scatter([], [], [], color="#fb923c", marker="^", s=26, alpha=0.85, depthshade=False)
    sc3_ok = ax3d.scatter([], [], [], color="#4ade80", marker="*", s=78, edgecolors="#052e16", lw=0.4, depthshade=False)
    sc2_un = ax2d.scatter([], [], color="#fb923c", marker="^", s=22, alpha=0.9, zorder=6)
    sc2_ok = ax2d.scatter([], [], color="#4ade80", marker="*", s=64, edgecolors="#052e16", lw=0.4, zorder=7)
    trails3, drops3, fovs3, pts3, trails2, pts2, links3, links2 = ([] for _ in range(8))
    for u in range(6):
        c = UAV_COLORS[u]
        trails3.append(ax3d.plot([], [], [], color=c, lw=1.4, alpha=0.75)[0])
        drops3.append(ax3d.plot([], [], [], color=c, lw=0.6, ls=":", alpha=0.5)[0])
        fovs3.append(ax3d.plot([], [], [], color=c, lw=0.8, alpha=0.35)[0])
        pts3.append(ax3d.plot([], [], [], marker="o", ms=6.2, color=c, mec="#fff", mew=0.6, ls="")[0])
        trails2.append(ax2d.plot([], [], color=c, lw=1.2, alpha=0.7, zorder=6)[0])
        pts2.append(ax2d.plot([], [], marker="o", ms=5.2, color=c, mec="#fff", mew=0.5, ls="", zorder=8)[0])
        links3.append(ax3d.plot([], [], [], lw=1.6, alpha=0.85)[0])
        links2.append(ax2d.plot([], [], lw=1.3, alpha=0.85, zorder=7)[0])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w_px}x{h_px}",
         "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    hist_t, hist_tgt, hist_unc = [], [], []
    pos_hist = np.stack([fr["pos_xy"] for fr in frames], axis=0)
    try:
        for idx, fr in enumerate(frames):
            t_i = fr["step"]
            hist_t.append(t_i); hist_tgt.append(fr["confirmed_count"]); hist_unc.append(fr["unc_sum"])
            im_u.set_data(fr["gcs_u"])
            ok = fr["confirmed_mask"]; un = ~ok
            ux, uy, ox, oy = txy[un, 0], txy[un, 1], txy[ok, 0], txy[ok, 1]
            sc3_un._offsets3d = (ux, uy, np.zeros_like(ux)); sc3_ok._offsets3d = (ox, oy, np.zeros_like(ox))
            sc2_un.set_offsets(np.column_stack([ux, uy]) if len(ux) else np.empty((0, 2)))
            sc2_ok.set_offsets(np.column_stack([ox, oy]) if len(ox) else np.empty((0, 2)))
            i0, pos, dest = max(0, idx - 40), fr["pos_xy"], fr["dest"]
            for u in range(6):
                px, py = float(pos[u, 0]), float(pos[u, 1])
                tx_h, ty_h = pos_hist[i0 : idx + 1, u, 0], pos_hist[i0 : idx + 1, u, 1]
                trails3[u].set_data_3d(tx_h, ty_h, np.full_like(tx_h, z_uav))
                drops3[u].set_data_3d([px, px], [py, py], [0.0, z_uav])
                fovs3[u].set_data_3d(px + fov_r * cos_t, py + fov_r * sin_t, np.zeros_like(theta))
                pts3[u].set_data_3d([px], [py], [z_uav])
                trails2[u].set_data(tx_h, ty_h); pts2[u].set_data([px], [py])
                d_u = int(dest[u])
                if d_u == 6:
                    links3[u].set(color="#4ade80", ls="-"); links3[u].set_data_3d([px, 0.0], [py, 0.0], [z_uav, 4.0])
                    links2[u].set(color="#4ade80", ls="-"); links2[u].set_data([px, 0.0], [py, 0.0])
                elif 0 <= d_u < 6 and d_u != u:
                    qx, qy = float(pos[d_u, 0]), float(pos[d_u, 1])
                    links3[u].set(color="#22d3ee", ls="--"); links3[u].set_data_3d([px, qx], [py, qy], [z_uav, z_uav])
                    links2[u].set(color="#22d3ee", ls="--"); links2[u].set_data([px, qx], [py, qy])
                else:
                    links3[u].set_data_3d([], [], []); links2[u].set_data([], [])
            line_tgt.set_data(hist_t, hist_tgt); line_unc.set_data(hist_t, hist_unc)
            pdr_live = (100.0 * fr["gcs_received"] / fr["gcs_offered"]) if fr["gcs_offered"] > 0 else 0.0
            hud_text.set_text(
                f"Step {t_i:3d}/{n_steps}   |   Return: {fr['cum_return']:+8.1f}   |   "
                f"Confirmed: {fr['confirmed_count']:2d}/25   |   GCS Unc: {fr['unc_sum']:5.1f}   |   "
                f"Safety Viol: {fr['safety_viol']:3d}   |   GCS RX/Off: {fr['gcs_received']}/{fr['gcs_offered']} ({pdr_live:4.1f}%)"
            )
            ax3d.view_init(elev=30, azim=-56 + 0.14 * t_i)
            fig.canvas.draw()
            assert proc.stdin is not None
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())
        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {stderr[-500:]}")
    finally:
        plt.close(fig)


def _save_comparison_png(results: List[Dict[str, Any]], eval_seed: int, out_png: Path) -> None:
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(4.1 * len(results), 4.4), dpi=130, facecolor="#0b1120")
    axes = [axes] if len(results) == 1 else list(axes)
    for ax, item in zip(axes, results):
        scene, frames = item["rollout"]["scene"], item["rollout"]["frames"]
        fr = frames[-1]
        pos_hist = np.stack([f["pos_xy"] for f in frames], axis=0)
        ax.set_facecolor("#0f172a")
        ax.imshow(fr["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000], cmap="viridis_r", vmin=0.0, vmax=1.0, alpha=0.92)
        for cx, cy, hx, hy, _ in scene["buildings"]:
            ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#1e293b", ec="#94a3b8", lw=0.5, alpha=0.85))
        for bx, by, br in scene["blackouts"]:
            ax.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#fca5a5", lw=0.7, ls="--", alpha=0.14))
        for u in range(6):
            ax.plot(pos_hist[:, u, 0], pos_hist[:, u, 1], color=UAV_COLORS[u], lw=1.0, alpha=0.8)
        txy, ok = scene["targets_xy"], fr["confirmed_mask"]
        ax.scatter(txy[~ok, 0], txy[~ok, 1], color="#fb923c", marker="^", s=16)
        ax.scatter(txy[ok, 0], txy[ok, 1], color="#4ade80", marker="*", s=48, edgecolors="#052e16", lw=0.3)
        ax.scatter([0.0], [0.0], color="#facc15", marker="D", s=40, edgecolors="#fff", lw=0.6)
        ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_xticks([]); ax.set_yticks([])
        lbl = ALGO_LABELS.get(item["algo"], item["algo"].upper())
        ax.set_title(f"{lbl} (step {item['best_step']})\nRet {fr['cum_return']:+.0f} | Tgt {fr['confirmed_count']}/25 | Unc {fr['unc_sum']:.0f}",
                     color="#f8fafc", fontsize=9.2, fontweight="bold", pad=5)
    fig.suptitle(f"V425 Best Checkpoints — Identical Held-Out Warp World (Seed {eval_seed})",
                 color="#f8fafc", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Render 5 NVIDIA Warp rollout MP4 videos for V425 best checkpoints.")
    p.add_argument("--repo-id", default="duy95/uav_v425_baselines")
    p.add_argument("--algos", default=",".join(DEFAULT_ALGOS))
    p.add_argument("--train-seed", type=int, default=44)
    p.add_argument("--eval-seed", type=int, default=20260401)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full horizon (200 steps)")
    p.add_argument("--out-dir", default="artifacts/uav_v425_videos")
    p.add_argument("--cache-dir", default="artifacts/hf_v425_cache")
    p.add_argument("--zip", action="store_true", help="Bundle all MP4s + PNG + manifest into one ZIP")
    args = p.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    algos = [a.strip().lower() for a in args.algos.split(",") if a.strip()]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[VIS] device={device} | algos={algos} | eval_seed={args.eval_seed} | fps={args.fps}")
    results, manifest_rows = [], []

    for algo in algos:
        t0 = time.perf_counter()
        print(f"\n[VIS] === {algo.upper()} ===")
        bundle = _hf_download_run(args.repo_id, algo, args.train_seed, cache_dir)
        rollout = _run_warp_rollout(bundle, args.eval_seed, device, args.max_steps)
        mp4_name = f"uav_v425_{algo}_best_step{bundle['best_step']}_seed{args.eval_seed}.mp4"
        mp4_path = out_dir / mp4_name
        _render_algo_video(bundle, rollout, args.eval_seed, mp4_path, fps=args.fps, dpi=args.dpi)
        last = rollout["frames"][-1]
        print(
            f"[VIS] {algo.upper()} done in {time.perf_counter() - t0:.1f}s -> {mp4_path.name} "
            f"({mp4_path.stat().st_size / 1e6:.2f} MB) | Ret={last['cum_return']:+.1f} "
            f"Tgt={last['confirmed_count']}/25 Unc={last['unc_sum']:.1f}"
        )
        results.append({"algo": algo, "best_step": bundle["best_step"], "rollout": rollout})
        manifest_rows.append({
            "algo": algo, "best_actor_step": bundle["best_step"], "actor_sha256": bundle["ckpt_sha256"],
            "mp4_file": mp4_name, "mp4_sha256": sha256_file(mp4_path), "mp4_bytes": mp4_path.stat().st_size,
            "rollout_eval_seed": args.eval_seed, "rollout_steps": rollout["horizon"],
            "rollout_return": last["cum_return"], "rollout_confirmed_targets": last["confirmed_count"],
            "rollout_gcs_uncertainty_sum": last["unc_sum"], "rollout_safety_violations": last["safety_viol"],
            "rollout_gcs_offered": last["gcs_offered"], "rollout_gcs_received": last["gcs_received"],
            "test4000_reference": bundle["heldout"],
        })

    comp_png = out_dir / f"uav_v425_5algos_comparison_seed{args.eval_seed}.png"
    _save_comparison_png(results, args.eval_seed, comp_png)
    split_mp4 = out_dir / f"uav_v425_5algos_sidebyside_seed{args.eval_seed}.mp4"
    split_name = None
    if len(results) >= 2:
        from scripts.visualize_v425_splitscreen import render_splitscreen_video
        t_sp = time.perf_counter()
        render_splitscreen_video(results, args.eval_seed, split_mp4, _find_ffmpeg(), fps=args.fps, dpi=args.dpi)
        split_name = split_mp4.name
        print(f"[VIS] Split-screen clip ready in {time.perf_counter() - t_sp:.1f}s -> {split_name} ({split_mp4.stat().st_size / 1e6:.2f} MB)")
    manifest_p = out_dir / f"uav_v425_visualization_manifest_seed{args.eval_seed}.json"
    manifest_p.write_text(json.dumps({
        "repo_id": args.repo_id, "eval_seed": args.eval_seed, "device": str(device),
        "world_source_digest": source_digest(), "splitscreen_mp4": split_name, "videos": manifest_rows,
    }, indent=2), encoding="utf-8")

    if args.zip:
        zip_p = out_dir / f"uav_v425_5algos_videos_seed{args.eval_seed}.zip"
        with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_STORED) as zf:
            if split_name:
                zf.write(split_mp4, arcname=split_name)
            for row in manifest_rows:
                zf.write(out_dir / row["mp4_file"], arcname=row["mp4_file"])
            zf.write(comp_png, arcname=comp_png.name); zf.write(manifest_p, arcname=manifest_p.name)
        print(f"\n[VIS] ZIP ready: {zip_p} ({zip_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
