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
from matplotlib.patches import Circle, Rectangle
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
    _as_confirmed_mask,
    _as_dest_int,
    _as_gcs_u_2d,
    _as_pos_xy,
    _as_targets_xy,
    _build_pos_hist,
    _draw_visual_legend_card,
    _filter_blackouts,
    _filter_buildings,
)
from scripts.visualize_v425_single_clips import (
    _check_vid_args, _close_ffmpeg, _finite_in, _format_viol, _open_ffmpeg,
    _safe_float, _safe_int, _safe_step, _scene_legend_handles,
    render_single_2d_video, render_single_3d_video,
)

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}
ALGO_COLORS = {
    "mappo": "#9333ea", "masac": "#16a34a", "facmac": "#475569",
    "matd3": "#ea580c", "maddpg": "#dc2626",
}


def render_splitscreen_3d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: float = 12, dpi: float = 100,
) -> bool:
    """Render one synchronized Light-Studio Full-HD 3D MP4 (5 arenas + Visual Legend Card)."""
    fps, dpi = _check_vid_args(fps, dpi)
    n = len(results)
    if n < 2:
        return False
    if n > 5:
        raise ValueError(f"render_splitscreen_3d_video supports at most 5 algorithms, got {n}")
    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    if n_frames < 1:
        raise ValueError("render_splitscreen_3d_video: all rollouts must contain at least 1 frame")
    use_grid2x3 = n >= 3
    fig_w, fig_h = (19.2, 10.8) if use_grid2x3 else (14.4, 7.6)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_FIG)
    try:
        steps_seq = [max(_safe_step(it["rollout"]["frames"][i], i) for it in results) for i in range(n_frames)]
        step_min = min(steps_seq) if steps_seq else 0
        step_max = max(steps_seq) if steps_seq else max(0, n_frames - 1)
        step_span = max(1, step_max - step_min)
        banner = fig.suptitle(
            f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step {steps_seq[0]:3d}/{step_max}  •  Held-Out Seed {eval_seed}",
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
            pos_hist = _build_pos_hist(frames[:n_frames])
            artist3d = Scene3DArtist(ax, scene, frames[0].get("gcs_u"), compact=True)
            algo = str(item.get("algo") or "unknown").strip().lower()
            lbl = ALGO_LABELS.get(algo, algo.upper())
            title = ax.set_title("", color=TEXT_PRIMARY, fontsize=10.0, fontweight="bold", pad=3)
            panels.append({
                "algo": algo, "lbl": lbl, "best_step": item.get("best_step") if item.get("best_step") is not None else "?",
                "n_targets": max(1, artist3d.targets_xy.shape[0]),
                "frames": frames, "pos_hist": pos_hist, "artist3d": artist3d, "title": title,
            })

        if use_grid2x3:
            ax_leg = fig.add_subplot(gs[1, 2])
            _draw_visual_legend_card(ax_leg, len(panels[0]["artist3d"].buildings), len(panels[0]["artist3d"].blackouts))
        else:
            fig.legend(
                handles=_scene_legend_handles(), loc="lower center", ncol=3,
                bbox_to_anchor=(0.5, 0.012), fontsize=7.4, frameon=True,
                facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
            )

        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        if cw < 2 or ch < 2:
            raise ValueError(f"render_splitscreen_3d_video: canvas too small ({cw}x{ch}) for dpi={dpi}")
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx in range(n_frames):
                    step_disp = steps_seq[idx]
                    banner.set_text(
                        f"NVIDIA Warp FP32 — 3D Synchronized {n}-Algorithm Rollout  •  Step {step_disp:3d}/{step_max}  •  Held-Out Seed {eval_seed}"
                    )
                    azim = -58.0 + 0.34 * (step_disp % 18000)
                    elev = 28.0 + 3.5 * math.sin(2.0 * math.pi * ((step_disp - step_min) / step_span))
                    for pn in panels:
                        fr = pn["frames"][idx]
                        pn["artist3d"].update(fr, pn["pos_hist"], idx, azim=azim, elev=elev)
                        pn["title"].set_text(
                            f"{pn['lbl']} (step {pn['best_step']})  |  Ret {_safe_float(fr.get('cum_return')):+.0f}\n"
                            f"Targets {_safe_int(fr.get('confirmed_count')):2d}/{pn['n_targets']}  •  Unc {_safe_float(fr.get('unc_sum')):5.1f}  •  Cum Viol {_format_viol(fr)}"
                        )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    if rgb.shape != (ch, cw, 3) or proc.stdin is None:
                        raise RuntimeError(f"Unexpected 3D split shape: {rgb.shape} != {(ch, cw, 3)}")
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "3D splitscreen", had_exc, out_mp4)
    finally:
        plt.close(fig)
    return True


def render_comparison_telemetry_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: float = 12, dpi: float = 100,
) -> bool:
    """Render one standalone Light-Studio 2x2 Live Telemetry Comparison MP4 across all algorithms."""
    fps, dpi = _check_vid_args(fps, dpi)
    n = len(results)
    if n < 2:
        return False
    if n > 5:
        raise ValueError(f"render_comparison_telemetry_video supports at most 5 algorithms, got {n}")
    n_frames = min(len(item["rollout"]["frames"]) for item in results)
    if n_frames < 1:
        raise ValueError("render_comparison_telemetry_video: all rollouts must contain at least 1 frame")
    n_steps = n_frames - 1

    all_ret = [v for it in results for fr in it["rollout"]["frames"][:n_frames] if np.isfinite(v := _finite_in(fr.get("cum_return"), -1e12, 1e12))]
    ret_min, ret_max = (min(all_ret), max(all_ret)) if all_ret else (-100.0, 100.0)
    span = ret_max - ret_min
    ret_pad = max(100.0, 0.08 * span) if math.isfinite(span) else 0.0
    ret_ylim = (ret_min - ret_pad, ret_max + ret_pad) if (math.isfinite(ret_min - ret_pad) and math.isfinite(ret_max + ret_pad)) else (-100.0, 100.0)
    valid_viols = [v for it in results for fr in it["rollout"]["frames"][:n_frames] if np.isfinite(v := _finite_in(fr.get("safety_viol"), 0.0, 1e12))]
    max_viol = max(1, math.ceil(max(valid_viols, default=1.0)))
    vio_top = max(5, (max_viol * 115 + 99) // 100 + 1)
    max_scene_tgt = max((_as_targets_xy(it["rollout"]["scene"].get("targets_xy")).shape[0] for it in results), default=25)
    max_obs_tgt = max((v for it in results for fr in it["rollout"]["frames"][:n_frames] if np.isfinite(v := _finite_in(fr.get("confirmed_count"), 0.0, 1e9))), default=0.0)
    max_targets = max(1, max_scene_tgt, math.ceil(max_obs_tgt))
    all_unc = [v for it in results for fr in it["rollout"]["frames"][:n_frames] if np.isfinite(v := _finite_in(fr.get("unc_sum"), 0.0, 1e12))]
    raw_unc_top = max(all_unc, default=0.0) * 1.08
    unc_top = max(410.0, raw_unc_top) if math.isfinite(raw_unc_top) else 410.0
    all_steps = [
        _safe_step(fr, idx)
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
            f"Live {n}-Algorithm Telemetry Comparison  •  Step {step_min:3d}/{step_max}  •  Same Held-Out World (Seed {eval_seed})",
            color=TEXT_PRIMARY, fontsize=14.5, fontweight="bold", y=0.965,
        )

        specs = [
            (ax_tgt, "Confirmed Targets (Higher is Better)", f"Targets (/{max_targets})", (0, max_targets + 1)),
            (ax_unc, "GCS Dempster-Shafer Uncertainty Sum (Lower is Better)", "Uncertainty Sum", (0, unc_top)),
            (ax_ret, "Cumulative Episode Return (Higher is Better)", "Return", ret_ylim),
            (ax_vio, "Cumulative Safety Violations — Monotonic (Lower is Better)", "Cumulative Violations", (0, vio_top)),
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
            algo = str(item.get("algo") or "unknown").strip().lower()
            bstep = item.get("best_step") if item.get("best_step") is not None else "?"
            lbl = f"{ALGO_LABELS.get(algo, algo.upper())} (step {bstep})"
            c = ALGO_COLORS.get(algo, "#0284c7")
            lines_tgt[i] = ax_tgt.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            lines_unc[i] = ax_unc.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            lines_ret[i] = ax_ret.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            lines_vio[i] = ax_vio.plot([], [], color=c, lw=2.3, **pt_kw)[0]
            legend_handles.append(Line2D([0], [0], color=c, lw=2.8, label=lbl))

        fig.legend(
            handles=legend_handles, loc="upper center", ncol=min(n, 5),
            bbox_to_anchor=(0.5, 0.915), fontsize=9.0, frameon=True,
            facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
        )

        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        if cw < 2 or ch < 2:
            raise ValueError(f"render_comparison_telemetry_video: canvas too small ({cw}x{ch}) for dpi={dpi}")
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
                    step_disp = max(_safe_step(it["rollout"]["frames"][idx], idx) for it in results)
                    banner.set_text(
                        f"Live {n}-Algorithm Telemetry Comparison  •  Step {step_disp:3d}/{step_max}  •  Same Held-Out World (Seed {eval_seed})"
                    )
                    for i, item in enumerate(results):
                        fr = item["rollout"]["frames"][idx]
                        h_t[i].append(_safe_step(fr, idx))
                        h_tgt[i].append(_finite_in(fr.get("confirmed_count"), 0.0, 1e9))
                        h_unc[i].append(_finite_in(fr.get("unc_sum"), 0.0, 1e12))
                        h_ret[i].append(_finite_in(fr.get("cum_return"), -1e12, 1e12))
                        h_vio[i].append(_finite_in(fr.get("safety_viol"), 0.0, 1e12))
                        lines_tgt[i].set_data(h_t[i], h_tgt[i])
                        lines_unc[i].set_data(h_t[i], h_unc[i])
                        lines_ret[i].set_data(h_t[i], h_ret[i])
                        lines_vio[i].set_data(h_t[i], h_vio[i])
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    if rgb.shape != (ch, cw, 3) or proc.stdin is None:
                        raise RuntimeError(f"Unexpected telemetry shape: {rgb.shape} != {(ch, cw, 3)}")
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "telemetry comparison", had_exc, out_mp4)
    finally:
        plt.close(fig)
    return True


def render_splitscreen_2d_video(
    results: List[Dict[str, Any]], eval_seed: int, out_mp4: Path,
    ffmpeg: str, fps: float = 12, dpi: float = 100,
) -> bool:
    """Render one synchronized Light-Studio 2D 1xN H.264 MP4 showing all algorithms side by side."""
    fps, dpi = _check_vid_args(fps, dpi)
    n = len(results)
    if n < 2:
        return False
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

        steps_seq = [max(_safe_step(it["rollout"]["frames"][i], i) for it in results) for i in range(n_frames)]
        step_max = max(steps_seq) if steps_seq else max(0, n_frames - 1)
        banner = fig.suptitle(
            f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step {steps_seq[0]:3d}/{step_max}  •  Held-Out Seed {eval_seed}",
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
            raw_fov = _safe_float(scene.get("fov_radius_m"), 0.0)
            fov_r = raw_fov if 0.0 < raw_fov <= 1e4 else 0.0
            pos_hist = _build_pos_hist(frames[:n_frames])
            valid_buildings = _filter_buildings(scene, need_h=False)
            valid_blackouts = _filter_blackouts(scene)
            targets_xy = _as_targets_xy(scene.get("targets_xy"))
            ax.set_facecolor(BG_AX)
            im_u = ax.imshow(_as_gcs_u_2d(frames[0].get("gcs_u")), origin="lower", extent=[0, 1000, 0, 1000],
                             cmap=UNC_CMAP, vmin=0.0, vmax=1.0, aspect="equal", alpha=0.95)
            for cx, cy, hx, hy in valid_buildings:
                ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#94a3b8", ec="#334155", lw=0.6, alpha=0.55, zorder=3))
            for bx, by, br in valid_blackouts:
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
                fp.set_visible(False)
                ax.add_patch(fp)
                fov_patches.append(fp)
                trails.append(ax.plot([], [], color=c, lw=1.1, alpha=0.75, zorder=7)[0])
                pts.append(ax.plot([], [], marker="o", ms=5.0, color=c, mec="#0f172a", mew=0.5, ls="", zorder=9)[0])
                blk_warn.append(ax.plot([], [], marker="o", ms=9.0, mfc="none", mec="#dc2626", mew=1.6, ls="", zorder=10)[0])
                links.append(ax.plot([], [], lw=1.4, alpha=0.92, zorder=8)[0])
            algo = str(item.get("algo") or "unknown").strip().lower()
            lbl = ALGO_LABELS.get(algo, algo.upper())
            title = ax.set_title("", color=TEXT_PRIMARY, fontsize=9.2, fontweight="bold", pad=6)
            panels.append({
                "lbl": lbl, "best_step": item.get("best_step") if item.get("best_step") is not None else "?", "frames": frames,
                "targets_xy": targets_xy, "n_targets": max(1, len(targets_xy)),
                "blackouts": valid_blackouts, "fov_r": fov_r,
                "pos_hist": pos_hist, "im_u": im_u, "sc_un": sc_un, "sc_ok": sc_ok,
                "trails": trails, "pts": pts, "blk_warn": blk_warn, "links": links,
                "fov_patches": fov_patches, "title": title,
            })

        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        if cw < 2 or ch < 2:
            raise ValueError(f"render_splitscreen_2d_video: canvas too small ({cw}x{ch}) for dpi={dpi}")
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx in range(n_frames):
                    step_disp = steps_seq[idx]
                    banner.set_text(
                        f"NVIDIA Warp FP32 — 2D Synchronized {n}-Algorithm Rollout  •  Step {step_disp:3d}/{step_max}  •  Held-Out Seed {eval_seed}"
                    )
                    i0 = max(0, idx - 35)
                    for pn in panels:
                        fr = pn["frames"][idx]
                        pn["im_u"].set_data(_as_gcs_u_2d(fr.get("gcs_u")))
                        txy = pn["targets_xy"]
                        ok = _as_confirmed_mask(fr.get("confirmed_mask"), txy.shape[0])
                        fin_t = np.isfinite(txy[:, 0]) & np.isfinite(txy[:, 1])
                        un, ok_f = (~ok) & fin_t, ok & fin_t
                        pn["sc_un"].set_offsets(txy[un] if un.any() else np.empty((0, 2)))
                        pn["sc_ok"].set_offsets(txy[ok_f] if ok_f.any() else np.empty((0, 2)))
                        pos = _as_pos_xy(fr.get("pos_xy"))
                        dest = _as_dest_int(fr.get("dest"))
                        ph = pn["pos_hist"]
                        blackouts = pn["blackouts"]
                        fov_r = pn["fov_r"]
                        n_u = min(6, pos.shape[0], ph.shape[1])
                        for u in range(n_u):
                            px, py = float(pos[u, 0]), float(pos[u, 1])
                            if not (np.isfinite(px) and np.isfinite(py)):
                                pn["fov_patches"][u].set_visible(False)
                                pn["trails"][u].set_data([], [])
                                pn["pts"][u].set_data([], [])
                                pn["blk_warn"][u].set_data([], [])
                                pn["links"][u].set_data([], [])
                                continue
                            pn["fov_patches"][u].set_visible(fov_r > 0.0)
                            if fov_r > 0.0:
                                pn["fov_patches"][u].center = (px, py)
                            tx_h, ty_h = ph[i0 : idx + 1, u, 0], ph[i0 : idx + 1, u, 1]
                            fin = np.isfinite(tx_h) & np.isfinite(ty_h)
                            pn["trails"][u].set_data(np.where(fin, tx_h, np.nan), np.where(fin, ty_h, np.nan))
                            pn["pts"][u].set_data([px], [py])
                            in_blk = any(math.hypot(px - bx, py - by) <= br for bx, by, br in blackouts)
                            if in_blk:
                                pn["blk_warn"][u].set_data([px], [py])
                            else:
                                pn["blk_warn"][u].set_data([], [])
                            d_u = int(dest[u]) if u < dest.size else -1
                            if d_u == 6:
                                pn["links"][u].set(color="#16a34a", ls="-")
                                pn["links"][u].set_data([px, 0.0], [py, 0.0])
                            elif 0 <= d_u < n_u and d_u != u:
                                qx, qy = float(pos[d_u, 0]), float(pos[d_u, 1])
                                if np.isfinite(qx) and np.isfinite(qy):
                                    pn["links"][u].set(color="#0284c7", ls="--")
                                    pn["links"][u].set_data([px, qx], [py, qy])
                                else:
                                    pn["links"][u].set_data([], [])
                            else:
                                pn["links"][u].set_data([], [])
                        for u in range(n_u, 6):
                            pn["fov_patches"][u].set_visible(False)
                            pn["trails"][u].set_data([], [])
                            pn["pts"][u].set_data([], [])
                            pn["blk_warn"][u].set_data([], [])
                            pn["links"][u].set_data([], [])
                        pn["title"].set_text(
                            f"{pn['lbl']} (step {pn['best_step']})  |  Viol {_format_viol(fr)}\n"
                            f"Ret {_safe_float(fr.get('cum_return')):+.0f} | Tgt {_safe_int(fr.get('confirmed_count')):2d}/{pn['n_targets']} | Unc {_safe_float(fr.get('unc_sum')):5.1f}"
                        )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    if rgb.shape != (ch, cw, 3) or proc.stdin is None:
                        raise RuntimeError(f"Unexpected 2D split shape: {rgb.shape} != {(ch, cw, 3)}")
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "2D splitscreen", had_exc, out_mp4)
    finally:
        plt.close(fig)
    return True


def run_render_job(job: Tuple[str, str, Dict[str, Any]]) -> Tuple[str, float, int]:
    """Lightweight spawn-safe render dispatcher (imports zero torch/warp in child workers)."""
    kind, out_mp4_str, kw = job
    if "out_mp4" in kw:
        raise ValueError("run_render_job: kw must not include 'out_mp4'")
    t0 = time.perf_counter()
    out_mp4 = Path(out_mp4_str)
    if kind == "single_3d":
        wrote = render_single_3d_video(out_mp4=out_mp4, **kw)
    elif kind == "single_2d":
        wrote = render_single_2d_video(out_mp4=out_mp4, **kw)
    elif kind == "split_3d":
        wrote = render_splitscreen_3d_video(out_mp4=out_mp4, **kw)
    elif kind == "split_2d":
        wrote = render_splitscreen_2d_video(out_mp4=out_mp4, **kw)
    elif kind == "cmp_telemetry":
        wrote = render_comparison_telemetry_video(out_mp4=out_mp4, **kw)
    else:
        raise ValueError(f"Unknown render job kind: {kind}")
    return out_mp4.name, time.perf_counter() - t0, (out_mp4.stat().st_size if wrote and out_mp4.is_file() else 0)
