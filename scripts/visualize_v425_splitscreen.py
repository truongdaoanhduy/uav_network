"""Render a synchronized 1xN split-screen MP4 comparing all algorithms side by side."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

UAV_COLORS = ("#38bdf8", "#f472b6", "#facc15", "#a78bfa", "#fb923c", "#2dd4bf")
ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}


def render_splitscreen_video(
    results: List[Dict[str, Any]],
    eval_seed: int,
    out_mp4: Path,
    ffmpeg: str,
    fps: int = 12,
    dpi: int = 100,
) -> None:
    """Render one synchronized H.264 MP4 showing all algorithms running t=0..T."""
    n = len(results)
    if n < 2:
        return
    # Ensure even pixel dimensions for libx264 yuv420p (e.g., n=5 -> 1920x540 at dpi=100)
    fig_w = round(3.84 * n, 2)
    fig_h = 5.4
    fig, axes = plt.subplots(1, n, figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0b1120")
    axes = list(axes)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.77, bottom=0.05, wspace=0.08)

    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    n_steps = n_frames - 1
    banner = fig.suptitle(
        f"NVIDIA Warp FP32 Synchronized Rollout Comparison  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.012,
        "Orange ▲ = Unconfirmed Target  |  Green ★ = GCS Confirmed  |  Green Line = UAV→GCS TX  |  Cyan Dashed = UAV→UAV Relay  |  Brighter Map = Lower GCS Uncertainty",
        color="#94a3b8", fontsize=8.4, ha="center",
    )

    panels = []
    for ax, item in zip(axes, results):
        scene = item["rollout"]["scene"]
        frames = item["rollout"]["frames"]
        pos_hist = np.stack([f["pos_xy"] for f in frames[:n_frames]], axis=0)
        ax.set_facecolor("#0f172a")
        im_u = ax.imshow(
            frames[0]["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000],
            cmap="viridis_r", vmin=0.0, vmax=1.0, aspect="equal", alpha=0.92,
        )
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

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    # Pad odd pixel if dpi rounding produced odd size
    crop_w, crop_h = w_px - (w_px % 2), h_px - (h_px % 2)
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{crop_w}x{crop_h}",
         "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        for idx in range(n_frames):
            banner.set_text(
                f"NVIDIA Warp FP32 Synchronized Rollout Comparison  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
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
            rgb = np.asarray(fig.canvas.buffer_rgba())[:crop_h, :crop_w, :3].tobytes()
            assert proc.stdin is not None
            proc.stdin.write(rgb)
        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg splitscreen failed: {stderr[-500:]}")
    finally:
        plt.close(fig)
