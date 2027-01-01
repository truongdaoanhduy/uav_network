"""Render a synchronized Full-HD 3D split-screen MP4 comparing all algorithms side by side."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.visualize_v425_3d_scene import Scene3DArtist

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}
ALGO_COLORS = {
    "mappo": "#d946ef", "masac": "#22c55e", "facmac": "#94a3b8",
    "matd3": "#f97316", "maddpg": "#ef4444",
}


def render_splitscreen_video(
    results: List[Dict[str, Any]],
    eval_seed: int,
    out_mp4: Path,
    ffmpeg: str,
    fps: int = 12,
    dpi: int = 100,
) -> None:
    """Render one synchronized Full-HD 3D H.264 MP4 showing all algorithms running t=0..T."""
    n = len(results)
    if n < 2:
        return
    use_grid2x3 = n >= 3
    fig_w, fig_h = (19.2, 10.8) if use_grid2x3 else (14.4, 7.2)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0b1120")

    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    n_steps = n_frames - 1
    banner = fig.suptitle(
        f"NVIDIA Warp FP32 — 3D Synchronized 5-Algorithm Rollout  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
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

    # Bottom-right live 5-algorithm comparison telemetry panel (when 2x3 layout)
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
        ax_cmp.set_title("Live 5-Algorithm Comparison (Same Held-Out World)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=6)
        for pn in panels:
            c = ALGO_COLORS.get(pn["algo"], "#38bdf8")
            cmp_lines_tgt[pn["algo"]] = ax_cmp.plot([], [], color=c, lw=2.0, label=pn["lbl"])[0]
            cmp_lines_unc[pn["algo"]] = ax_cmp2.plot([], [], color=c, lw=1.2, ls="--", alpha=0.65)[0]
        ax_cmp.legend(loc="upper left", fontsize=8.0, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", ncol=2)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    crop_w, crop_h = w_px - (w_px % 2), h_px - (h_px % 2)
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{crop_w}x{crop_h}",
         "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    hist_t: List[int] = []
    hist_tgt = {pn["algo"]: [] for pn in panels}
    hist_unc = {pn["algo"]: [] for pn in panels}
    try:
        for idx in range(n_frames):
            banner.set_text(
                f"NVIDIA Warp FP32 — 3D Synchronized 5-Algorithm Rollout  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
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
            rgb = np.asarray(fig.canvas.buffer_rgba())[:crop_h, :crop_w, :3].tobytes()
            assert proc.stdin is not None
            proc.stdin.write(rgb)
        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg 3D splitscreen failed: {stderr[-500:]}")
    finally:
        plt.close(fig)
