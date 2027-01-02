"""Render synchronized Light-Studio 3D (5 arenas + Visual Legend Card), 2D (1x5), and standalone 2x2 Telemetry MP4 clips."""
from __future__ import annotations

import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle
import numpy as np

from scripts.visualize_v425_3d_scene import (
    BG_AX,
    BG_FIG,
    BORDER_SUBTLE,
    GRID_COLOR,
    Scene3DArtist,
    TEXT_MUTED,
    TEXT_PRIMARY,
    UAV_COLORS,
    UNC_CMAP,
)
from scripts.visualize_v425_single_clips import (
    _close_ffmpeg,
    _format_viol,
    _open_ffmpeg,
    _scene_legend_handles,
    render_single_2d_video,
    render_single_3d_video,
)

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}
ALGO_COLORS = {
    "mappo": "#9333ea", "masac": "#16a34a", "facmac": "#475569",
    "matd3": "#ea580c", "maddpg": "#dc2626",
}


def _draw_visual_legend_card(ax_leg, n_buildings: int, n_blackouts: int) -> None:
    """Render a self-explanatory visual legend card in slot 6 of the 2x3 3D combined view."""
    ax_leg.set_facecolor(BG_AX)
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.set_xticks([]); ax_leg.set_yticks([])
    for sp in ax_leg.spines.values():
        sp.set_color(BORDER_SUBTLE)
        sp.set_linewidth(1.2)

    ax_leg.text(
        0.5, 0.942, "SCENARIO VISUAL GUIDE", color=TEXT_PRIMARY,
        fontsize=11.5, fontweight="bold", ha="center", va="top",
    )
    ax_leg.text(
        0.5, 0.875, "Multi-UAV Cooperative Search under RF Blackouts",
        color=TEXT_MUTED, fontsize=8.4, ha="center", va="top",
    )
    ax_leg.plot([0.06, 0.94], [0.825, 0.825], color=BORDER_SUBTLE, lw=0.9)

    handles = [
        Patch(facecolor="#94a3b8", edgecolor="#475569", alpha=0.45,
              label=f"{n_buildings} Glass 3D Buildings — Urban Obstacles (see-through)"),
        Patch(facecolor="#ef4444", edgecolor="#dc2626", alpha=0.35, ls="--",
              label=f"{n_blackouts} Red Cylinders — No-Networking (RF Blackout Zones)"),
        Patch(facecolor="#0284c7", edgecolor="#0284c7", alpha=0.28,
              label="6 Translucent 3D Cones — UAV Sensor FOV Footprint"),
        Patch(facecolor="#60a5fa", edgecolor="#94a3b8", alpha=0.85,
              label="Ground DS Floor — Blue (Unexplored) → White (Explored)"),
        Line2D([0], [0], color="#16a34a", lw=2.6, ls="-",
               label="Green Solid Beam — Direct UAV → GCS RF Link"),
        Line2D([0], [0], color="#0284c7", lw=2.2, ls="--",
               label="Blue Dashed Beam — Multi-Hop UAV → UAV Relay"),
        Line2D([0], [0], color="#f59e0b", marker="D", ms=8.0, mec="#0f172a", ls="",
               label="Gold Tower (0, 0) — Ground Control Station (GCS)"),
        Line2D([0], [0], color="#ea580c", marker="^", ms=7.2, mec="#7c2d12", ls="",
               label="Orange Triangle ▲ — Unconfirmed Ground Target"),
        Line2D([0], [0], color="#16a34a", marker="*", ms=10.5, mec="#052e16", ls="",
               label="Green Star ★ — Confirmed Target (Reported to GCS)"),
        Line2D([0], [0], marker="o", ms=9.5, mfc="none", mec="#dc2626", mew=2.0, ls="",
               label="Red Halo on UAV — Inside No-RF Blackout Zone"),
    ]
    ax_leg.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, 0.475),
        frameon=False, fontsize=8.2, labelcolor=TEXT_PRIMARY,
        handlelength=2.0, handletextpad=0.75, labelspacing=0.66,
    )

    note_box = FancyBboxPatch(
        (0.05, 0.028), 0.90, 0.105, boxstyle="round,pad=0.012",
        facecolor="#f1f5f9", edgecolor=BORDER_SUBTLE, lw=0.8,
    )
    ax_leg.add_patch(note_box)
    ax_leg.text(
        0.5, 0.080,
        "Ret = Cumulative Return  •  Unc = GCS Uncertainty Sum\n"
        "Viol = Cumulative Safety Violations (Monotonic)",
        color=TEXT_MUTED, fontsize=7.6, fontweight="medium", ha="center", va="center", linespacing=1.35,
    )


def render_splitscreen_3d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: int = 12, dpi: int = 100,
) -> None:
    """Render one synchronized Light-Studio Full-HD 3D MP4 (5 arenas + Visual Legend Card)."""
    n = len(results)
    if n < 2:
        return
    if n > 5:
        raise ValueError(f"render_splitscreen_3d_video supports at most 5 algorithms, got {n}")
    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    if n_frames < 1:
        raise ValueError("render_splitscreen_3d_video: all rollouts must contain at least 1 frame")
    use_grid2x3 = n >= 3
    fig_w, fig_h = (19.2, 10.8) if use_grid2x3 else (14.4, 7.6)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_FIG)
    try:
        n_steps = n_frames - 1
        banner = fig.suptitle(
            f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
            color=TEXT_PRIMARY, fontsize=15 if use_grid2x3 else 13, fontweight="bold", y=0.975,
        )

        if use_grid2x3:
            gs = fig.add_gridspec(2, 3, left=0.015, right=0.985, top=0.92, bottom=0.03, wspace=0.05, hspace=0.14)
            slots = [gs[0, 0], gs[0, 1], gs[0, 2], gs[1, 0], gs[1, 1]]
        else:
            gs = fig.add_gridspec(1, n, left=0.02, right=0.98, top=0.88, bottom=0.18, wspace=0.06)
            slots = [gs[0, i] for i in range(n)]

        panels = []
        for slot, item in zip(slots, results):
            ax = fig.add_subplot(slot, projection="3d", facecolor=BG_FIG)
            scene = item["rollout"]["scene"]
            frames = item["rollout"]["frames"]
            pos_hist = np.stack([f["pos_xy"] for f in frames[:n_frames]], axis=0)
            artist3d = Scene3DArtist(ax, scene, frames[0]["gcs_u"], compact=True)
            lbl = ALGO_LABELS.get(item["algo"], item["algo"].upper())
            title = ax.set_title("", color=TEXT_PRIMARY, fontsize=10.0, fontweight="bold", pad=3)
            panels.append({
                "algo": item["algo"], "lbl": lbl, "best_step": item["best_step"],
                "n_targets": max(1, len(scene["targets_xy"])),
                "frames": frames, "pos_hist": pos_hist, "artist3d": artist3d, "title": title,
            })

        ref_scene = results[0]["rollout"]["scene"]
        if use_grid2x3:
            ax_leg = fig.add_subplot(gs[1, 2])
            _draw_visual_legend_card(ax_leg, len(ref_scene["buildings"]), len(ref_scene["blackouts"]))
        else:
            fig.legend(
                handles=_scene_legend_handles(), loc="lower center", ncol=3,
                bbox_to_anchor=(0.5, 0.012), fontsize=7.4, frameon=True,
                facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
            )

        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx in range(n_frames):
                    banner.set_text(
                        f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
                    )
                    azim = -58.0 + 0.34 * idx
                    elev = 28.0 + 3.5 * math.sin(2.0 * math.pi * idx / max(1, n_steps))
                    for pn in panels:
                        fr = pn["frames"][idx]
                        pn["artist3d"].update(fr, pn["pos_hist"], idx, azim=azim, elev=elev)
                        pn["title"].set_text(
                            f"{pn['lbl']} (step {pn['best_step']})  |  Ret {fr['cum_return']:+.0f}\n"
                            f"Targets {fr['confirmed_count']:2d}/{pn['n_targets']}  •  Unc {fr['unc_sum']:5.1f}  •  Cum Viol {_format_viol(fr)}"
                        )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    assert rgb.shape == (ch, cw, 3), f"Unexpected 3D split shape: {rgb.shape} != {(ch, cw, 3)}"
                    assert proc.stdin is not None
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "3D splitscreen", had_exc, out_mp4)
    finally:
        plt.close(fig)


def render_comparison_telemetry_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: int = 12, dpi: int = 100,
) -> None:
    """Render one standalone Light-Studio 2x2 Live Telemetry Comparison MP4 across all algorithms."""
    n = len(results)
    if n < 2:
        return
    if n > 5:
        raise ValueError(f"render_comparison_telemetry_video supports at most 5 algorithms, got {n}")
    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    if n_frames < 1:
        raise ValueError("render_comparison_telemetry_video: all rollouts must contain at least 1 frame")
    n_steps = n_frames - 1

    all_ret = [
        float(fr["cum_return"])
        for item in results
        for fr in item["rollout"]["frames"][:n_frames]
        if fr.get("cum_return") is not None and np.isfinite(fr["cum_return"])
    ]
    if all_ret:
        ret_min, ret_max = min(all_ret), max(all_ret)
    else:
        ret_min, ret_max = -100.0, 100.0
    ret_pad = max(100.0, 0.08 * (ret_max - ret_min))
    max_viol = max(
        (
            int(fr["safety_viol"])
            for item in results
            for fr in item["rollout"]["frames"][:n_frames]
            if fr.get("safety_viol") is not None and np.isfinite(fr["safety_viol"])
        ),
        default=1,
    )
    max_targets = max((len(item["rollout"]["scene"]["targets_xy"]) for item in results), default=25)
    max_targets = max(1, max_targets)
    all_steps = [
        int(fr.get("step", idx))
        for item in results
        for idx, fr in enumerate(item["rollout"]["frames"][:n_frames])
    ]
    step_min = min(all_steps) if all_steps else 0
    step_max = max(all_steps) if all_steps else max(1, n_steps)
    x_lo, x_hi = (step_min - 0.5, step_min + 0.5) if step_max <= step_min else (step_min, step_max)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), dpi=dpi, facecolor=BG_FIG)
    try:
        fig.subplots_adjust(left=0.065, right=0.975, top=0.81, bottom=0.075, wspace=0.18, hspace=0.30)
        ax_tgt, ax_unc = axes[0, 0], axes[0, 1]
        ax_ret, ax_vio = axes[1, 0], axes[1, 1]

        banner = fig.suptitle(
            f"Live {n}-Algorithm Telemetry Comparison  •  Step 0/{n_steps}  •  Same Held-Out World (Seed {eval_seed})",
            color=TEXT_PRIMARY, fontsize=14.5, fontweight="bold", y=0.965,
        )

        specs = [
            (ax_tgt, "Confirmed Targets (Higher is Better)", f"Targets (/{max_targets})", (0, max_targets + 1)),
            (ax_unc, "GCS Dempster-Shafer Uncertainty Sum (Lower is Better)", "Uncertainty Sum", (0, 410)),
            (ax_ret, "Cumulative Episode Return (Higher is Better)", "Return", (ret_min - ret_pad, ret_max + ret_pad)),
            (ax_vio, "Cumulative Safety Violations — Monotonic (Lower is Better)", "Cumulative Violations", (0, max(5, int(max_viol * 1.15) + 1))),
        ]
        for ax, title, ylabel, ylim in specs:
            ax.set_facecolor(BG_AX)
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(*ylim)
            ax.set_title(title, color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=7)
            ax.set_xlabel("Warp Step t (dt = 1.0 s)", color=TEXT_PRIMARY, fontsize=8.8)
            ax.set_ylabel(ylabel, color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold")
            ax.tick_params(colors=TEXT_MUTED, labelsize=8.0)
            ax.grid(color=GRID_COLOR, lw=0.8, ls="--")
            for sp in ax.spines.values():
                sp.set_color(BORDER_SUBTLE)
        ax_ret.axhline(0.0, color="#94a3b8", lw=0.9, ls=":")

        lines_tgt, lines_unc, lines_ret, lines_vio = {}, {}, {}, {}
        legend_handles = []
        pt_kw = {"marker": "o", "ms": 4.5} if n_frames == 1 else {}
        for i, item in enumerate(results):
            algo = item["algo"]
            lbl = f"{ALGO_LABELS.get(algo, algo.upper())} (step {item['best_step']})"
            c = ALGO_COLORS.get(algo, "#0284c7")
            lines_tgt[i] = ax_tgt.plot([], [], color=c, lw=2.3, label=lbl, **pt_kw)[0]
            lines_unc[i] = ax_unc.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            lines_ret[i] = ax_ret.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            lines_vio[i] = ax_vio.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            legend_handles.append(Line2D([0], [0], color=c, lw=2.8, label=lbl))

        fig.legend(
            handles=legend_handles, loc="upper center", ncol=min(n, 5),
            bbox_to_anchor=(0.5, 0.915), fontsize=9.0, frameon=True,
            facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
        )

        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        h_t = {i: [] for i in range(n)}
        h_tgt = {i: [] for i in range(n)}
        h_unc = {i: [] for i in range(n)}
        h_ret = {i: [] for i in range(n)}
        h_vio = {i: [] for i in range(n)}
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx in range(n_frames):
                    step_disp = int(results[0]["rollout"]["frames"][idx].get("step", idx))
                    banner.set_text(
                        f"Live {n}-Algorithm Telemetry Comparison  •  Step {step_disp:3d}/{n_steps}  •  Same Held-Out World (Seed {eval_seed})"
                    )
                    for i, item in enumerate(results):
                        fr = item["rollout"]["frames"][idx]
                        h_t[i].append(int(fr.get("step", idx)))
                        h_tgt[i].append(fr["confirmed_count"])
                        h_unc[i].append(fr["unc_sum"])
                        h_ret[i].append(fr["cum_return"])
                        raw_v = fr.get("safety_viol", 0)
                        h_vio[i].append(int(raw_v) if raw_v is not None and np.isfinite(raw_v) else 0)
                        lines_tgt[i].set_data(h_t[i], h_tgt[i])
                        lines_unc[i].set_data(h_t[i], h_unc[i])
                        lines_ret[i].set_data(h_t[i], h_ret[i])
                        lines_vio[i].set_data(h_t[i], h_vio[i])
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    assert rgb.shape == (ch, cw, 3), f"Unexpected telemetry shape: {rgb.shape} != {(ch, cw, 3)}"
                    assert proc.stdin is not None
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "telemetry comparison", had_exc, out_mp4)
    finally:
        plt.close(fig)


def render_splitscreen_2d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: int = 12, dpi: int = 100,
) -> None:
    """Render one synchronized Light-Studio 2D 1xN H.264 MP4 showing all algorithms side by side."""
    n = len(results)
    if n < 2:
        return
    if n > 5:
        raise ValueError(f"render_splitscreen_2d_video supports at most 5 algorithms, got {n}")
    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    if n_frames < 1:
        raise ValueError("render_splitscreen_2d_video: all rollouts must contain at least 1 frame")
    fig_w = round(3.84 * n, 2)
    fig_h = 6.4 if n == 2 else (6.1 if n == 3 else 5.8)
    leg_ncol = 2 if n == 2 else (3 if n == 3 else 5)
    bot_pad = 0.23 if n == 2 else (0.18 if n == 3 else 0.13)
    banner_fs = 9.8 if n == 2 else (11.6 if n == 3 else 13.5)
    fig, axes = plt.subplots(1, n, figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_FIG)
    try:
        axes = list(axes)
        fig.subplots_adjust(left=0.012, right=0.988, top=0.78, bottom=bot_pad, wspace=0.08)

        n_steps = n_frames - 1
        banner = fig.suptitle(
            f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step 0/{n_steps}  •  Held-Out Seed {eval_seed}",
            color=TEXT_PRIMARY, fontsize=banner_fs, fontweight="bold", y=0.96,
        )
        fig.legend(
            handles=_scene_legend_handles(), loc="lower center", ncol=leg_ncol,
            bbox_to_anchor=(0.5, 0.012), fontsize=7.2 if n <= 3 else 7.4, frameon=True,
            facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
            handlelength=1.5, columnspacing=0.95,
        )

        panels = []
        for ax, item in zip(axes, results):
            scene, frames = item["rollout"]["scene"], item["rollout"]["frames"]
            fov_r = float(scene["fov_radius_m"])
            pos_hist = np.stack([f["pos_xy"] for f in frames[:n_frames]], axis=0)
            ax.set_facecolor(BG_AX)
            im_u = ax.imshow(frames[0]["gcs_u"], origin="lower", extent=[0, 1000, 0, 1000],
                             cmap=UNC_CMAP, vmin=0.0, vmax=1.0, aspect="equal", alpha=0.95)
            for cx, cy, hx, hy, _ in scene["buildings"]:
                ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#94a3b8", ec="#334155", lw=0.6, alpha=0.55, zorder=3))
            for bx, by, br in scene["blackouts"]:
                ax.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#dc2626", lw=1.0, ls="--", alpha=0.24, hatch="///", zorder=4))
                ax.text(
                    bx, by, "NO RF", color="#991b1b", fontsize=5.2, fontweight="bold", ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#fee2e2", edgecolor="#dc2626", alpha=0.86, lw=0.45),
                )
            ax.scatter([0.0], [0.0], color="#f59e0b", marker="D", s=50, edgecolors="#0f172a", lw=0.7, zorder=10)
            ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(BORDER_SUBTLE); sp.set_linewidth(1.0)
            sc_un = ax.scatter([], [], color="#ea580c", marker="^", s=22, edgecolors="#7c2d12", lw=0.35, alpha=0.95, zorder=7)
            sc_ok = ax.scatter([], [], color="#16a34a", marker="*", s=62, edgecolors="#052e16", lw=0.35, zorder=8)
            trails, pts, links, fov_patches, blk_warn = [], [], [], [], []
            for u in range(6):
                c = UAV_COLORS[u]
                fp = Circle((0.0, 0.0), fov_r, fc=c, ec=c, lw=0.8, alpha=0.18, zorder=5)
                ax.add_patch(fp)
                fov_patches.append(fp)
                trails.append(ax.plot([], [], color=c, lw=1.1, alpha=0.75, zorder=7)[0])
                pts.append(ax.plot([], [], marker="o", ms=5.0, color=c, mec="#0f172a", mew=0.5, ls="", zorder=9)[0])
                blk_warn.append(ax.plot([], [], marker="o", ms=9.0, mfc="none", mec="#dc2626", mew=1.6, ls="", zorder=10)[0])
                links.append(ax.plot([], [], lw=1.4, alpha=0.92, zorder=8)[0])
            lbl = ALGO_LABELS.get(item["algo"], item["algo"].upper())
            title = ax.set_title("", color=TEXT_PRIMARY, fontsize=9.2, fontweight="bold", pad=6)
            panels.append({
                "lbl": lbl, "best_step": item["best_step"], "scene": scene, "frames": frames,
                "n_targets": max(1, len(scene["targets_xy"])),
                "pos_hist": pos_hist, "im_u": im_u, "sc_un": sc_un, "sc_ok": sc_ok,
                "trails": trails, "pts": pts, "blk_warn": blk_warn, "links": links,
                "fov_patches": fov_patches, "title": title,
            })

        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx in range(n_frames):
                    banner.set_text(
                        f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step {idx:3d}/{n_steps}  •  Held-Out Seed {eval_seed}"
                    )
                    i0 = max(0, idx - 35)
                    for pn in panels:
                        fr = pn["frames"][idx]
                        pn["im_u"].set_data(fr["gcs_u"])
                        txy = np.asarray(pn["scene"]["targets_xy"], dtype=float).reshape(-1, 2)
                        ok = np.asarray(fr["confirmed_mask"], dtype=bool)
                        un = ~ok
                        pn["sc_un"].set_offsets(txy[un] if un.any() else np.empty((0, 2)))
                        pn["sc_ok"].set_offsets(txy[ok] if ok.any() else np.empty((0, 2)))
                        pos, dest, ph = fr["pos_xy"], fr["dest"], pn["pos_hist"]
                        blackouts = pn["scene"]["blackouts"]
                        for u in range(6):
                            px, py = float(pos[u, 0]), float(pos[u, 1])
                            pn["fov_patches"][u].center = (px, py)
                            pn["trails"][u].set_data(ph[i0 : idx + 1, u, 0], ph[i0 : idx + 1, u, 1])
                            pn["pts"][u].set_data([px], [py])
                            in_blk = any((px - bx) ** 2 + (py - by) ** 2 <= br ** 2 for bx, by, br in blackouts)
                            if in_blk:
                                pn["blk_warn"][u].set_data([px], [py])
                            else:
                                pn["blk_warn"][u].set_data([], [])
                            d_u = int(dest[u]) if np.isfinite(dest[u]) else -1
                            if d_u == 6:
                                pn["links"][u].set(color="#16a34a", ls="-")
                                pn["links"][u].set_data([px, 0.0], [py, 0.0])
                            elif 0 <= d_u < 6 and d_u != u:
                                pn["links"][u].set(color="#0284c7", ls="--")
                                pn["links"][u].set_data([px, float(pos[d_u, 0])], [py, float(pos[d_u, 1])])
                            else:
                                pn["links"][u].set_data([], [])
                        pn["title"].set_text(
                            f"{pn['lbl']} (step {pn['best_step']})  |  Viol {_format_viol(fr)}\n"
                            f"Ret {fr['cum_return']:+.0f} | Tgt {fr['confirmed_count']:2d}/{pn['n_targets']} | Unc {fr['unc_sum']:5.1f}"
                        )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    assert rgb.shape == (ch, cw, 3), f"Unexpected 2D split shape: {rgb.shape} != {(ch, cw, 3)}"
                    assert proc.stdin is not None
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "2D splitscreen", had_exc, out_mp4)
    finally:
        plt.close(fig)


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
    elif kind == "cmp_telemetry":
        render_comparison_telemetry_video(out_mp4=out_mp4, **kw)
    else:
        raise ValueError(f"Unknown render job kind: {kind}")
    return out_mp4.name, time.perf_counter() - t0, (out_mp4.stat().st_size if out_mp4.is_file() else 0)
