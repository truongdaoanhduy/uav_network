"""Render separate standalone 3D (pure 3D arena) and 2D (top-down + telemetry) MP4 clips per algorithm."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from scripts.visualize_v425_3d_scene import Scene3DArtist, UAV_COLORS

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}


def _open_ffmpeg(ffmpeg: str, w_px: int, h_px: int, fps: int, out_mp4: Path, err_f) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [ffmpeg, "-y", "-nostats", "-loglevel", "warning",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w_px}x{h_px}",
         "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-threads", "1", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
         "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f,
    )


def _close_ffmpeg(proc: subprocess.Popen, err_f, label: str, had_exc: bool, out_mp4: Path | None = None) -> None:
    if had_exc:
        if proc.poll() is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        proc.wait()
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if out_mp4 is not None:
            out_mp4.unlink(missing_ok=True)
        try:
            err_f.seek(0)
            tail = err_f.read().decode("utf-8", errors="replace").strip()[-500:]
            if tail:
                print(f"[ffmpeg {label} stderr on abort]: {tail}", file=sys.stderr)
        except Exception:
            pass
        return
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except Exception:
            pass
    rc = proc.wait()
    if rc != 0:
        if out_mp4 is not None:
            out_mp4.unlink(missing_ok=True)
        err_f.seek(0)
        stderr = err_f.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg {label} failed (rc={rc}): {stderr[-500:]}")


def _test_ref_str(bundle: Dict[str, Any]) -> str:
    ho = bundle["heldout"]
    return (
        f"Test4000 Ref: Ret {ho.get('mean_episode_return', 0):+.1f} | "
        f"Tgt {ho.get('mean_gcs_true_targets', 0):.2f}/25 | "
        f"Unc {ho.get('mean_gcs_uncertainty_sum', 0):.1f} | "
        f"PDR {ho.get('gcs_matured_pdr_pct', 0):.1f}%"
    )


def render_single_3d_video(
    bundle: Dict[str, Any], rollout: Dict[str, Any], eval_seed: int,
    out_mp4: Path, ffmpeg: str, fps: int = 12, dpi: int = 100, phys_digest: str = "",
) -> None:
    """Render one standalone pure-3D HD (1280x720) MP4 clip for a single algorithm."""
    scene, frames, algo = rollout["scene"], rollout["frames"], bundle["algo"]
    if not frames:
        raise ValueError(f"render_single_3d_video({algo}): rollout contains no frames")
    label = ALGO_LABELS.get(algo, algo.upper())
    n_steps = len(frames) - 1

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="#0b1120")
    try:
        ax3d = fig.add_axes([0.02, 0.05, 0.96, 0.82], projection="3d", facecolor="#0b1120")
        artist3d = Scene3DArtist(ax3d, scene, frames[0]["gcs_u"], compact=False)

        fig.suptitle(
            f"3D NVIDIA Warp Rollout  |  {label}  "
            f"(Best Step {bundle['best_step']}  •  SHA256 {bundle['ckpt_sha256'][:12]}  •  Seed {eval_seed})",
            color="#f8fafc", fontsize=13.0, fontweight="bold", y=0.968,
        )
        hud = fig.text(0.5, 0.916, "", color="#cbd5e1", fontsize=8.8, ha="center",
                       bbox=dict(boxstyle="round,pad=0.26", facecolor="#1e293b", edgecolor="#334155"))
        fig.text(
            0.5, 0.014,
            f"{_test_ref_str(bundle)}   |   Physics Digest: {phys_digest}   |   "
            "Green Beam=UAV→GCS  •  Cyan=Relay  •  Red Cylinder=Blackout",
            color="#94a3b8", fontsize=7.6, ha="center",
        )

        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        pos_hist = np.stack([fr["pos_xy"] for fr in frames], axis=0)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx, fr in enumerate(frames):
                    t_i = fr["step"]
                    azim = -58.0 + 0.34 * t_i
                    elev = 28.0 + 3.5 * math.sin(2.0 * math.pi * t_i / max(1, n_steps))
                    artist3d.update(fr, pos_hist, idx, azim=azim, elev=elev)
                    pdr = (100.0 * fr["gcs_received"] / fr["gcs_offered"]) if fr["gcs_offered"] > 0 else 0.0
                    hud.set_text(
                        f"Step {t_i:3d}/{n_steps}   |   Return: {fr['cum_return']:+8.1f}   |   "
                        f"Confirmed: {fr['confirmed_count']:2d}/25   |   GCS Unc: {fr['unc_sum']:5.1f}   |   "
                        f"Safety Viol: {fr['safety_viol']:3d}   |   GCS RX/Off: {fr['gcs_received']}/{fr['gcs_offered']} ({pdr:4.1f}%)"
                    )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    assert rgb.shape == (ch, cw, 3), f"Unexpected 3D frame shape: {rgb.shape} != {(ch, cw, 3)}"
                    assert proc.stdin is not None
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "3D single", had_exc, out_mp4)
    finally:
        plt.close(fig)


def render_single_2d_video(
    bundle: Dict[str, Any], rollout: Dict[str, Any], eval_seed: int,
    out_mp4: Path, ffmpeg: str, fps: int = 12, dpi: int = 100, phys_digest: str = "",
) -> None:
    """Render one standalone 2D top-down + live telemetry HD (1280x720) MP4 clip for a single algorithm."""
    scene, frames, algo = rollout["scene"], rollout["frames"], bundle["algo"]
    if not frames:
        raise ValueError(f"render_single_2d_video({algo}): rollout contains no frames")
    label = ALGO_LABELS.get(algo, algo.upper())
    n_steps = len(frames) - 1

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="#0b1120")
    try:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0],
                              left=0.05, right=0.95, top=0.86, bottom=0.10, wspace=0.22)
        ax2d = fig.add_subplot(gs[0, 0], facecolor="#0f172a")
        ax_m = fig.add_subplot(gs[0, 1], facecolor="#0f172a")
        ax_m2 = ax_m.twinx()

        im_u = ax2d.imshow(frames[0]["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000],
                           cmap="viridis_r", vmin=0.0, vmax=1.0, aspect="equal", alpha=0.92)
        cbar = fig.colorbar(im_u, ax=ax2d, fraction=0.044, pad=0.025)
        cbar.set_label("GCS Uncertainty u", color="#cbd5e1", fontsize=8.0)
        cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for cx, cy, hx, hy, _ in scene["buildings"]:
            ax2d.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#1e293b", ec="#94a3b8", lw=0.65, alpha=0.88))
        for bx, by, br in scene["blackouts"]:
            ax2d.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#fca5a5", lw=0.9, ls="--", alpha=0.16))
        ax2d.scatter([0.0], [0.0], color="#facc15", marker="D", s=65, edgecolors="#fff", lw=0.7, zorder=8)
        ax2d.set_xlim(0, 1000); ax2d.set_ylim(0, 1000)
        ax2d.set_xlabel("X (m)", color="#cbd5e1", fontsize=8.5)
        ax2d.set_ylabel("Y (m)", color="#cbd5e1", fontsize=8.5)
        ax2d.tick_params(colors="#94a3b8", labelsize=7.5)
        ax2d.set_title("2D GCS Dempster-Shafer Uncertainty Map & UAV Trajectories",
                       color="#e2e8f0", fontsize=9.6, fontweight="bold", pad=6)

        ax_m.set_xlim(0, max(1, n_steps)); ax_m.set_ylim(0, 26); ax_m2.set_ylim(0, 410)
        ax_m.set_xlabel("Warp Step t (dt = 1.0 s)", color="#cbd5e1", fontsize=8.5)
        ax_m.set_ylabel("Confirmed Targets", color="#4ade80", fontsize=8.5)
        ax_m2.set_ylabel("GCS Uncertainty Sum", color="#38bdf8", fontsize=8.5)
        ax_m.tick_params(colors="#94a3b8", labelsize=7.5)
        ax_m2.tick_params(axis="y", colors="#38bdf8", labelsize=7.5)
        ax_m.grid(color="#1e293b", lw=0.6, ls="--")
        for sp in (*ax_m.spines.values(), *ax_m2.spines.values()):
            sp.set_color("#334155")
        line_tgt, = ax_m.plot([], [], color="#4ade80", lw=2.2, label="Confirmed Targets")
        line_unc, = ax_m2.plot([], [], color="#38bdf8", lw=1.9, ls="-.", label="GCS Uncertainty")
        ax_m.legend(
            [line_tgt, line_unc], [line_tgt.get_label(), line_unc.get_label()],
            loc="upper left", facecolor="#1e293b", edgecolor="#334155",
            labelcolor="#e2e8f0", fontsize=7.5, framealpha=0.88,
        )
        ax_m.set_title("Live Rollout Telemetry (Deterministic Best Actor)",
                       color="#e2e8f0", fontsize=9.6, fontweight="bold", pad=6)

        fig.suptitle(
            f"2D NVIDIA Warp Rollout  |  {label}  "
            f"(Best Step {bundle['best_step']}  •  SHA256 {bundle['ckpt_sha256'][:12]}  •  Seed {eval_seed})",
            color="#f8fafc", fontsize=13.0, fontweight="bold", y=0.965,
        )
        hud = fig.text(0.5, 0.912, "", color="#cbd5e1", fontsize=8.8, ha="center",
                       bbox=dict(boxstyle="round,pad=0.26", facecolor="#1e293b", edgecolor="#334155"))
        fig.text(0.5, 0.016, f"{_test_ref_str(bundle)}   |   Physics Digest: {phys_digest}",
                 color="#94a3b8", fontsize=7.8, ha="center")

        txy = scene["targets_xy"]
        sc_un = ax2d.scatter([], [], color="#fb923c", marker="^", s=24, alpha=0.9, zorder=6)
        sc_ok = ax2d.scatter([], [], color="#4ade80", marker="*", s=70, edgecolors="#052e16", lw=0.4, zorder=7)
        trails, pts, links = [], [], []
        for u in range(6):
            c = UAV_COLORS[u]
            trails.append(ax2d.plot([], [], color=c, lw=1.3, alpha=0.75, zorder=6)[0])
            pts.append(ax2d.plot([], [], marker="o", ms=5.6, color=c, mec="#fff", mew=0.5, ls="", zorder=8)[0])
            links.append(ax2d.plot([], [], lw=1.4, alpha=0.88, zorder=7)[0])

        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        hist_t: List[int] = []
        hist_tgt: List[int] = []
        hist_unc: List[float] = []
        pos_hist = np.stack([fr["pos_xy"] for fr in frames], axis=0)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx, fr in enumerate(frames):
                    t_i = fr["step"]
                    hist_t.append(t_i); hist_tgt.append(fr["confirmed_count"]); hist_unc.append(fr["unc_sum"])
                    im_u.set_data(fr["gcs_u"])
                    ok = np.asarray(fr["confirmed_mask"], dtype=bool); un = ~ok
                    ux, uy, ox, oy = txy[un, 0], txy[un, 1], txy[ok, 0], txy[ok, 1]
                    sc_un.set_offsets(np.column_stack([ux, uy]) if len(ux) else np.empty((0, 2)))
                    sc_ok.set_offsets(np.column_stack([ox, oy]) if len(ox) else np.empty((0, 2)))
                    i0, pos, dest = max(0, idx - 40), fr["pos_xy"], fr["dest"]
                    for u in range(6):
                        px, py = float(pos[u, 0]), float(pos[u, 1])
                        trails[u].set_data(pos_hist[i0 : idx + 1, u, 0], pos_hist[i0 : idx + 1, u, 1])
                        pts[u].set_data([px], [py])
                        d_u = int(dest[u])
                        if d_u == 6:
                            links[u].set(color="#4ade80", ls="-"); links[u].set_data([px, 0.0], [py, 0.0])
                        elif 0 <= d_u < 6 and d_u != u:
                            links[u].set(color="#22d3ee", ls="--")
                            links[u].set_data([px, float(pos[d_u, 0])], [py, float(pos[d_u, 1])])
                        else:
                            links[u].set_data([], [])
                    line_tgt.set_data(hist_t, hist_tgt); line_unc.set_data(hist_t, hist_unc)
                    pdr = (100.0 * fr["gcs_received"] / fr["gcs_offered"]) if fr["gcs_offered"] > 0 else 0.0
                    hud.set_text(
                        f"Step {t_i:3d}/{n_steps}   |   Return: {fr['cum_return']:+8.1f}   |   "
                        f"Confirmed: {fr['confirmed_count']:2d}/25   |   GCS Unc: {fr['unc_sum']:5.1f}   |   "
                        f"Safety Viol: {fr['safety_viol']:3d}   |   GCS RX/Off: {fr['gcs_received']}/{fr['gcs_offered']} ({pdr:4.1f}%)"
                    )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    assert rgb.shape == (ch, cw, 3), f"Unexpected 2D frame shape: {rgb.shape} != {(ch, cw, 3)}"
                    assert proc.stdin is not None
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "2D single", had_exc, out_mp4)
    finally:
        plt.close(fig)
