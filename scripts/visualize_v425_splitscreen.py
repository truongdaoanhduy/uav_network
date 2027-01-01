"""Render synchronized 3D (2x3 Full-HD) and 2D (1x5) split-screen MP4 clips comparing all algorithms."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from scripts.visualize_v425_3d_scene import Scene3DArtist, UAV_COLORS
from scripts.visualize_v425_single_clips import render_single_2d_video, render_single_3d_video

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}
ALGO_COLORS = {
    "mappo": "#d946ef", "masac": "#22c55e", "facmac": "#94a3b8",
    "matd3": "#f97316", "maddpg": "#ef4444",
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


def _close_ffmpeg(proc: subprocess.Popen, err_f, label: str, had_exc: bool) -> None:
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except Exception:
            pass
    if had_exc:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        try:
            err_f.seek(0)
            tail = err_f.read().decode("utf-8", errors="replace").strip()[-500:]
            if tail:
                print(f"[ffmpeg {label} stderr on abort]: {tail}", file=sys.stderr)
        except Exception:
            pass
        return
    rc = proc.wait()
    if rc != 0:
        err_f.seek(0)
        stderr = err_f.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg {label} failed (rc={rc}): {stderr[-500:]}")


def render_splitscreen_3d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: int = 12, dpi: int = 100,
) -> None:
    """Render one synchronized Full-HD 3D H.264 MP4 showing all algorithms running t=0..T."""
    n = len(results)
    if n < 2:
        return
    if n > 5:
        raise ValueError(f"render_splitscreen_3d_video supports at most 5 algorithms, got {n}")
    use_grid2x3 = n >= 3
    fig_w, fig_h = (19.2, 10.8) if use_grid2x3 else (14.4, 7.2)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0b1120")

    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    n_steps = n_frames - 1
    banner = fig.suptitle(
        f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
        color="#f8fafc", fontsize=15 if use_grid2x3 else 13, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.01,
        "3D City: 15 Shaded Buildings  |  Red Cylinders = RF Blackouts  |  Gold Tower = GCS  |  "
        "Orange ▲ = Unconfirmed  |  Green ★ = Confirmed  |  Green Beam = UAV→GCS  |  Cyan Dashed = UAV→UAV Relay",
        color="#94a3b8", fontsize=8.8 if use_grid2x3 else 8.0, ha="center",
    )

    if use_grid2x3:
        gs = fig.add_gridspec(2, 3, left=0.015, right=0.985, top=0.92, bottom=0.045, wspace=0.05, hspace=0.14)
        slots = [gs[0, 0], gs[0, 1], gs[0, 2], gs[1, 0], gs[1, 1]]
    else:
        gs = fig.add_gridspec(1, n, left=0.02, right=0.98, top=0.88, bottom=0.06, wspace=0.06)
        slots = [gs[0, i] for i in range(n)]

    panels = []
    for slot, item in zip(slots, results):
        ax = fig.add_subplot(slot, projection="3d", facecolor="#0b1120")
        scene = item["rollout"]["scene"]
        frames = item["rollout"]["frames"]
        pos_hist = np.stack([f["pos_xy"] for f in frames[:n_frames]], axis=0)
        artist3d = Scene3DArtist(ax, scene, frames[0]["gcs_u"], compact=True)
        lbl = ALGO_LABELS.get(item["algo"], item["algo"].upper())
        title = ax.set_title("", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=2)
        panels.append({
            "algo": item["algo"], "lbl": lbl, "best_step": item["best_step"],
            "frames": frames, "pos_hist": pos_hist, "artist3d": artist3d, "title": title,
        })

    ax_cmp, cmp_lines_tgt, cmp_lines_unc = None, {}, {}
    if use_grid2x3:
        ax_cmp = fig.add_subplot(gs[1, 2], facecolor="#0f172a")
        ax_cmp2 = ax_cmp.twinx()
        ax_cmp.set_xlim(0, max(1, n_steps)); ax_cmp.set_ylim(0, 26); ax_cmp2.set_ylim(0, 410)
        ax_cmp.set_xlabel("Warp Step t (dt = 1.0 s)", color="#cbd5e1", fontsize=8.5)
        ax_cmp.set_ylabel("Confirmed Targets (solid)", color="#4ade80", fontsize=8.5)
        ax_cmp2.set_ylabel("GCS Uncertainty Sum (dashed)", color="#38bdf8", fontsize=8.5)
        ax_cmp.tick_params(colors="#94a3b8", labelsize=7.5)
        ax_cmp2.tick_params(axis="y", colors="#38bdf8", labelsize=7.5)
        ax_cmp.grid(color="#1e293b", lw=0.6, ls="--")
        for sp in (*ax_cmp.spines.values(), *ax_cmp2.spines.values()):
            sp.set_color("#334155")
        ax_cmp.set_title(f"Live {n}-Algorithm Comparison (Same Held-Out World)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=6)
        for pn in panels:
            c = ALGO_COLORS.get(pn["algo"], "#38bdf8")
            cmp_lines_tgt[pn["algo"]] = ax_cmp.plot([], [], color=c, lw=2.0, label=pn["lbl"])[0]
            cmp_lines_unc[pn["algo"]] = ax_cmp2.plot([], [], color=c, lw=1.2, ls="--", alpha=0.65)[0]
        ax_cmp.legend(loc="upper left", fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", ncol=2)

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
    hist_t: List[int] = []
    hist_tgt = {pn["algo"]: [] for pn in panels}
    hist_unc = {pn["algo"]: [] for pn in panels}
    with tempfile.TemporaryFile() as err_f:
        proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
        had_exc = False
        try:
            for idx in range(n_frames):
                banner.set_text(
                    f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
                )
                azim = -58.0 + 0.34 * idx
                elev = 28.0 + 3.5 * math.sin(2.0 * math.pi * idx / max(1, n_steps))
                hist_t.append(idx)
                for pn in panels:
                    fr = pn["frames"][idx]
                    pn["artist3d"].update(fr, pn["pos_hist"], idx, azim=azim, elev=elev)
                    pn["title"].set_text(
                        f"{pn['lbl']} (step {pn['best_step']})  |  Ret {fr['cum_return']:+.0f}\n"
                        f"Targets {fr['confirmed_count']:2d}/25  •  Unc {fr['unc_sum']:5.1f}  •  Viol {fr['safety_viol']:3d}"
                    )
                    hist_tgt[pn["algo"]].append(fr["confirmed_count"])
                    hist_unc[pn["algo"]].append(fr["unc_sum"])
                    if ax_cmp is not None:
                        cmp_lines_tgt[pn["algo"]].set_data(hist_t, hist_tgt[pn["algo"]])
                        cmp_lines_unc[pn["algo"]].set_data(hist_t, hist_unc[pn["algo"]])
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                assert rgb.shape == (ch, cw, 3), f"Unexpected 3D split shape: {rgb.shape} != {(ch, cw, 3)}"
                assert proc.stdin is not None
                proc.stdin.write(rgb.tobytes())
        except Exception:
            had_exc = True
            raise
        finally:
            plt.close(fig)
            _close_ffmpeg(proc, err_f, "3D splitscreen", had_exc)


def render_splitscreen_2d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: int = 12, dpi: int = 100,
) -> None:
    """Render one synchronized 2D 1xN H.264 MP4 showing all algorithms side by side."""
    n = len(results)
    if n < 2:
        return
    fig_w = round(3.84 * n, 2)
    fig, axes = plt.subplots(1, n, figsize=(fig_w, 5.4), dpi=dpi, facecolor="#0b1120")
    axes = list(axes)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.77, bottom=0.05, wspace=0.08)

    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    n_steps = n_frames - 1
    banner = fig.suptitle(
        f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.012,
        "Orange ▲ = Unconfirmed  |  Green ★ = Confirmed  |  Green Line = UAV→GCS TX  |  Cyan Dashed = UAV→UAV Relay  |  Brighter = Lower Uncertainty",
        color="#94a3b8", fontsize=8.4, ha="center",
    )

    panels = []
    for ax, item in zip(axes, results):
        scene, frames = item["rollout"]["scene"], item["rollout"]["frames"]
        pos_hist = np.stack([f["pos_xy"] for f in frames[:n_frames]], axis=0)
        ax.set_facecolor("#0f172a")
        im_u = ax.imshow(frames[0]["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000],
                         cmap="viridis_r", vmin=0.0, vmax=1.0, aspect="equal", alpha=0.92)
        for cx, cy, hx, hy, _ in scene["buildings"]:
            ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#1e293b", ec="#94a3b8", lw=0.5, alpha=0.85))
        for bx, by, br in scene["blackouts"]:
            ax.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#fca5a5", lw=0.8, ls="--", alpha=0.16))
        ax.scatter([0.0], [0.0], color="#facc15", marker="D", s=46, edgecolors="#fff", lw=0.6, zorder=8)
        ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#334155"); sp.set_linewidth(1.0)
        sc_un = ax.scatter([], [], color="#fb923c", marker="^", s=18, alpha=0.9, zorder=6)
        sc_ok = ax.scatter([], [], color="#4ade80", marker="*", s=54, edgecolors="#052e16", lw=0.35, zorder=7)
        trails, pts, links = [], [], []
        for u in range(6):
            c = UAV_COLORS[u]
            trails.append(ax.plot([], [], color=c, lw=1.1, alpha=0.72, zorder=6)[0])
            pts.append(ax.plot([], [], marker="o", ms=4.8, color=c, mec="#fff", mew=0.45, ls="", zorder=8)[0])
            links.append(ax.plot([], [], lw=1.2, alpha=0.88, zorder=7)[0])
        lbl = ALGO_LABELS.get(item["algo"], item["algo"].upper())
        title = ax.set_title("", color="#f8fafc", fontsize=9.2, fontweight="bold", pad=6)
        panels.append({
            "lbl": lbl, "best_step": item["best_step"], "scene": scene, "frames": frames,
            "pos_hist": pos_hist, "im_u": im_u, "sc_un": sc_un, "sc_ok": sc_ok,
            "trails": trails, "pts": pts, "links": links, "title": title,
        })

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
    with tempfile.TemporaryFile() as err_f:
        proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
        had_exc = False
        try:
            for idx in range(n_frames):
                banner.set_text(
                    f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
                )
                i0 = max(0, idx - 35)
                for pn in panels:
                    fr = pn["frames"][idx]
                    pn["im_u"].set_data(fr["gcs_u"])
                    txy, ok = pn["scene"]["targets_xy"], fr["confirmed_mask"]
                    un = ~ok
                    pn["sc_un"].set_offsets(txy[un] if un.any() else np.empty((0, 2)))
                    pn["sc_ok"].set_offsets(txy[ok] if ok.any() else np.empty((0, 2)))
                    pos, dest, ph = fr["pos_xy"], fr["dest"], pn["pos_hist"]
                    for u in range(6):
                        px, py = float(pos[u, 0]), float(pos[u, 1])
                        pn["trails"][u].set_data(ph[i0 : idx + 1, u, 0], ph[i0 : idx + 1, u, 1])
                        pn["pts"][u].set_data([px], [py])
                        d_u = int(dest[u])
                        if d_u == 6:
                            pn["links"][u].set(color="#4ade80", ls="-")
                            pn["links"][u].set_data([px, 0.0], [py, 0.0])
                        elif 0 <= d_u < 6 and d_u != u:
                            pn["links"][u].set(color="#22d3ee", ls="--")
                            pn["links"][u].set_data([px, float(pos[d_u, 0])], [py, float(pos[d_u, 1])])
                        else:
                            pn["links"][u].set_data([], [])
                    pn["title"].set_text(
                        f"{pn['lbl']} (step {pn['best_step']})\n"
                        f"Ret {fr['cum_return']:+.0f} | Tgt {fr['confirmed_count']:2d}/25 | Unc {fr['unc_sum']:5.1f}"
                    )
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                assert rgb.shape == (ch, cw, 3), f"Unexpected 2D split shape: {rgb.shape} != {(ch, cw, 3)}"
                assert proc.stdin is not None
                proc.stdin.write(rgb.tobytes())
        except Exception:
            had_exc = True
            raise
        finally:
            plt.close(fig)
            _close_ffmpeg(proc, err_f, "2D splitscreen", had_exc)


def run_render_job(job: Tuple[str, str, Dict[str, Any]]) -> Tuple[str, float, int]:
    """Lightweight spawn-safe render dispatcher (imports zero torch/warp in child workers)."""
    kind, out_mp4_str, kw = job
    t0 = time.perf_counter()
    out_mp4 = Path(out_mp4_str)
    if kind == "single_3d":
        render_single_3d_video(out_mp4=out_mp4, **kw)
    elif kind == "single_2d":
        render_single_2d_video(out_mp4=out_mp4, **kw)
    elif kind == "split_3d":
        render_splitscreen_3d_video(out_mp4=out_mp4, **kw)
    elif kind == "split_2d":
        render_splitscreen_2d_video(out_mp4=out_mp4, **kw)
    else:
        raise ValueError(f"Unknown render job kind: {kind}")
    return out_mp4.name, time.perf_counter() - t0, out_mp4.stat().st_size
