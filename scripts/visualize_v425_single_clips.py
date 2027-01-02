"""Render separate standalone Light-Studio 3D (pure 3D arena + visual legend) and 2D (top-down + telemetry) MP4 clips."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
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
    _filter_blackouts,
    _filter_buildings,
    _safe_float,
)

ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}


def _open_ffmpeg(ffmpeg: str, w_px: int, h_px: int, fps: float, out_mp4: Path, err_f) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [ffmpeg, "-y", "-nostats", "-loglevel", "warning",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w_px}x{h_px}",
         "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-threads", "1", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
         "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f,
    )


def _safe_unlink(p: Path | None) -> None:
    if p is not None:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _kill_and_reap(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def _close_ffmpeg(proc: subprocess.Popen, err_f, label: str, had_exc: bool, out_mp4: Path | None = None) -> None:
    if had_exc:
        _kill_and_reap(proc)
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _safe_unlink(out_mp4)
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
        except BaseException:
            _kill_and_reap(proc)
            _safe_unlink(out_mp4)
            raise
    timed_out = False
    try:
        rc = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        _kill_and_reap(proc)
        timed_out = True
        rc = -9
    except BaseException:
        _kill_and_reap(proc)
        _safe_unlink(out_mp4)
        raise
    if rc != 0:
        _safe_unlink(out_mp4)
        try:
            err_f.seek(0)
            stderr = err_f.read().decode("utf-8", errors="replace")[-500:]
        except Exception:
            stderr = ""
        to_note = " (timed out after 60s)" if timed_out else ""
        raise RuntimeError(f"ffmpeg {label} failed (rc={rc}){to_note}: {stderr}")


def _check_vid_args(fps: Any, dpi: Any) -> Tuple[float, float]:
    out: List[float] = []
    for name, val, lo, hi in (("fps", fps, 1e-3, 240.0), ("dpi", dpi, 10.0, 600.0)):
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}")
        v = _safe_float(val, float("nan"))
        if not (math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}")
        out.append(v)
    return out[0], out[1]


def _finite_in(val: Any, lo: float, hi: float, default: float = np.nan) -> float:
    v = _safe_float(val, default)
    return v if (math.isfinite(v) and lo <= v <= hi) else default


def _safe_int(val: Any, default: int = 0) -> int:
    v = _safe_float(val, float("nan"))
    return int(round(v)) if math.isfinite(v) else default


def _safe_step(fr: Dict[str, Any], idx: int) -> int:
    return max(-10**9, min(10**9, _safe_int(fr.get("step", idx) if isinstance(fr, dict) else idx, idx)))


def _test_ref_str(bundle: Dict[str, Any]) -> str:
    raw_ho = bundle.get("heldout") if isinstance(bundle, dict) else None
    ho = raw_ho if isinstance(raw_ho, dict) else {}
    return (
        f"Test4000 Ref: Ret {_safe_float(ho.get('mean_episode_return')):+.1f} | "
        f"Tgt {_safe_float(ho.get('mean_gcs_true_targets')):.2f}/25 | "
        f"Unc {_safe_float(ho.get('mean_gcs_uncertainty_sum')):.1f} | "
        f"PDR {_safe_float(ho.get('gcs_matured_pdr_pct')):.1f}%"
    )


def _format_viol(fr: Dict[str, Any]) -> str:
    fr = fr if isinstance(fr, dict) else {}
    cum = _safe_int(fr.get("safety_viol", 0), 0)
    step_v = _safe_int(fr.get("step_safety_viol", 0), 0)
    return f"{cum:3d} (+{step_v})" if step_v > 0 else f"{cum:3d}"


def _scene_legend_handles() -> List[Any]:
    return [
        Patch(facecolor="#94a3b8", edgecolor="#475569", alpha=0.45, label="3D Building (Obstacle)"),
        Patch(facecolor="#ef4444", edgecolor="#dc2626", alpha=0.35, ls="--", label="No-RF Blackout Zone"),
        Patch(facecolor="#0284c7", edgecolor="#0284c7", alpha=0.28, label="UAV Sensor FOV Cone"),
        Patch(facecolor="#60a5fa", edgecolor="#94a3b8", alpha=0.85, label="Unexplored Floor (Blue→White)"),
        Line2D([0], [0], color="#16a34a", lw=2.4, ls="-", label="UAV→GCS Direct Link"),
        Line2D([0], [0], color="#0284c7", lw=2.0, ls="--", label="UAV→UAV Relay Link"),
        Line2D([0], [0], color="#f59e0b", marker="D", ms=7.0, mec="#0f172a", ls="", label="GCS Antenna"),
        Line2D([0], [0], color="#ea580c", marker="^", ms=6.5, mec="#7c2d12", ls="", label="Target (Unconfirmed)"),
        Line2D([0], [0], color="#16a34a", marker="*", ms=9.5, mec="#052e16", ls="", label="Target (Confirmed)"),
        Line2D([0], [0], marker="o", ms=8.5, mfc="none", mec="#dc2626", mew=1.8, ls="", label="UAV Inside No-RF Zone"),
    ]


def render_single_3d_video(
    bundle: Dict[str, Any], rollout: Dict[str, Any], eval_seed: int,
    out_mp4: Path, ffmpeg: str, fps: float = 12, dpi: float = 100, phys_digest: str = "",
) -> bool:
    """Render one standalone Light-Studio 3D HD (1280x720) MP4 clip with visual legend."""
    fps, dpi = _check_vid_args(fps, dpi)
    bundle = bundle if isinstance(bundle, dict) else {}
    rollout = rollout if isinstance(rollout, dict) else {}
    scene = rollout.get("scene") if isinstance(rollout.get("scene"), dict) else {}
    frames = [fr if isinstance(fr, dict) else {} for fr in (rollout.get("frames") if isinstance(rollout.get("frames"), list) else [])]
    algo = str(bundle.get("algo") or "unknown").strip().lower()
    if not frames:
        raise ValueError(f"render_single_3d_video({algo}): rollout contains no frames")
    label = ALGO_LABELS.get(algo, algo.upper())
    steps_seq = [_safe_step(fr, i) for i, fr in enumerate(frames)]
    step_min = min(steps_seq) if steps_seq else 0
    step_max = max(steps_seq) if steps_seq else max(0, len(frames) - 1)
    step_span = max(1, step_max - step_min)
    n_targets = max(1, _as_targets_xy(scene.get("targets_xy")).shape[0])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor=BG_FIG)
    try:
        ax3d = fig.add_axes([0.02, 0.125, 0.96, 0.745], projection="3d", facecolor=BG_FIG)
        artist3d = Scene3DArtist(ax3d, scene, frames[0].get("gcs_u"), compact=False)

        fig.suptitle(
            f"3D NVIDIA Warp Rollout  |  {label}  "
            f"(Best Step {bundle.get('best_step') if bundle.get('best_step') is not None else '?'}  •  SHA256 {str(bundle.get('ckpt_sha256') or 'unknown')[:12]}  •  Seed {eval_seed})",
            color=TEXT_PRIMARY, fontsize=13.0, fontweight="bold", y=0.968,
        )
        hud = fig.text(
            0.5, 0.914, "", color=TEXT_PRIMARY, fontsize=8.8, fontweight="medium", ha="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_AX, edgecolor=BORDER_SUBTLE, lw=0.9),
        )
        fig.legend(
            handles=_scene_legend_handles(), loc="lower center", ncol=5,
            bbox_to_anchor=(0.5, 0.036), fontsize=7.6, frameon=True,
            facecolor=BG_AX, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY,
            handlelength=1.6, columnspacing=1.1, handletextpad=0.5,
        )
        fig.text(
            0.5, 0.008,
            f"{_test_ref_str(bundle)}   |   Physics Digest: {phys_digest}",
            color=TEXT_MUTED, fontsize=7.4, ha="center",
        )

        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        if cw < 2 or ch < 2:
            raise ValueError(f"render_single_3d_video: canvas too small ({cw}x{ch}) for dpi={dpi}")
        pos_hist = _build_pos_hist(frames)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx, fr in enumerate(frames):
                    t_i = steps_seq[idx]
                    azim = -58.0 + 0.34 * (t_i % 18000)
                    elev = 28.0 + 3.5 * math.sin(2.0 * math.pi * ((t_i - step_min) / step_span))
                    artist3d.update(fr, pos_hist, idx, azim=azim, elev=elev)
                    g_off = _safe_int(fr.get("gcs_offered", 0), 0)
                    g_rx = _safe_int(fr.get("gcs_received", 0), 0)
                    pdr = (100.0 * (g_rx / g_off)) if g_off > 0 else 0.0
                    hud.set_text(
                        f"Step {t_i:3d}/{step_max}   |   Return: {_safe_float(fr.get('cum_return')):+8.1f}   |   "
                        f"Confirmed: {_safe_int(fr.get('confirmed_count')):2d}/{n_targets}   |   GCS Unc: {_safe_float(fr.get('unc_sum')):5.1f}   |   "
                        f"Cum Viol: {_format_viol(fr)}   |   GCS RX/Off: {g_rx}/{g_off} ({pdr:4.1f}%)"
                    )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    if rgb.shape != (ch, cw, 3) or proc.stdin is None:
                        raise RuntimeError(f"Unexpected 3D frame shape: {rgb.shape} != {(ch, cw, 3)}")
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "3D single", had_exc, out_mp4)
    finally:
        plt.close(fig)
    return True


def render_single_2d_video(
    bundle: Dict[str, Any], rollout: Dict[str, Any], eval_seed: int,
    out_mp4: Path, ffmpeg: str, fps: float = 12, dpi: float = 100, phys_digest: str = "",
) -> bool:
    """Render one standalone Light-Studio 2D top-down + live telemetry HD (1280x720) MP4 clip."""
    fps, dpi = _check_vid_args(fps, dpi)
    bundle = bundle if isinstance(bundle, dict) else {}
    rollout = rollout if isinstance(rollout, dict) else {}
    scene = rollout.get("scene") if isinstance(rollout.get("scene"), dict) else {}
    frames = [fr if isinstance(fr, dict) else {} for fr in (rollout.get("frames") if isinstance(rollout.get("frames"), list) else [])]
    algo = str(bundle.get("algo") or "unknown").strip().lower()
    if not frames:
        raise ValueError(f"render_single_2d_video({algo}): rollout contains no frames")
    label = ALGO_LABELS.get(algo, algo.upper())
    steps_seq = [_safe_step(fr, i) for i, fr in enumerate(frames)]
    step_min = min(steps_seq) if steps_seq else 0
    step_max = max(steps_seq) if steps_seq else max(0, len(frames) - 1)
    x_lo, x_hi = (step_min - 0.5, step_min + 0.5) if step_max <= step_min else (step_min, step_max)
    raw_fov = _safe_float(scene.get("fov_radius_m"), 0.0)
    fov_r = raw_fov if 0.0 < raw_fov <= 1e4 else 0.0
    txy_init = _as_targets_xy(scene.get("targets_xy"))
    n_targets = max(1, txy_init.shape[0])
    max_obs_tgt = max((v for fr in frames if np.isfinite(v := _finite_in(fr.get("confirmed_count"), 0.0, 1e9))), default=0.0)
    tgt_top = max(n_targets, math.ceil(max_obs_tgt)) + 1
    all_unc = [v for fr in frames if np.isfinite(v := _finite_in(fr.get("unc_sum"), 0.0, 1e12))]
    raw_unc_top = max(all_unc, default=0.0) * 1.08
    unc_top = max(410.0, raw_unc_top) if math.isfinite(raw_unc_top) else 410.0

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor=BG_FIG)
    try:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0],
                              left=0.055, right=0.945, top=0.85, bottom=0.11, wspace=0.24)
        ax2d = fig.add_subplot(gs[0, 0], facecolor=BG_AX)
        ax_m = fig.add_subplot(gs[0, 1], facecolor=BG_AX)
        ax_m2 = ax_m.twinx()

        im_u = ax2d.imshow(_as_gcs_u_2d(frames[0].get("gcs_u")), origin="lower", extent=[0, 1000, 0, 1000],
                           cmap=UNC_CMAP, vmin=0.0, vmax=1.0, aspect="equal", alpha=0.95)
        cbar = fig.colorbar(im_u, ax=ax2d, fraction=0.044, pad=0.025)
        cbar.set_label("GCS Uncertainty u (Blue=Unexplored → White=Explored)", color=TEXT_PRIMARY, fontsize=7.6)
        cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)
        valid_buildings = _filter_buildings(scene, need_h=False)
        valid_blackouts = _filter_blackouts(scene)
        for cx, cy, hx, hy in valid_buildings:
            ax2d.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#94a3b8", ec="#334155", lw=0.75, alpha=0.55, zorder=3))
        for bx, by, br in valid_blackouts:
            ax2d.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#dc2626", lw=1.2, ls="--", alpha=0.24, hatch="///", zorder=4))
            ax2d.text(bx, by, "NO RF", color="#991b1b", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=5,
                      bbox=dict(boxstyle="round,pad=0.12", facecolor="#fee2e2", edgecolor="#ef4444", alpha=0.82, lw=0.5))
        ax2d.scatter([0.0], [0.0], color="#f59e0b", marker="D", s=72, edgecolors="#0f172a", lw=0.9, zorder=10)
        ax2d.set_xlim(0, 1000); ax2d.set_ylim(0, 1000)
        ax2d.set_xlabel("X (m)", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold")
        ax2d.set_ylabel("Y (m)", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold")
        ax2d.tick_params(colors=TEXT_MUTED, labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color(BORDER_SUBTLE)
        ax2d.set_title("2D Uncertainty Map, UAV FOVs, No-RF Zones & RF Links",
                       color=TEXT_PRIMARY, fontsize=9.6, fontweight="bold", pad=6)

        ax_m.set_xlim(x_lo, x_hi); ax_m.set_ylim(0, tgt_top); ax_m2.set_ylim(0, unc_top)
        ax_m.set_xlabel("Warp Step t (dt = 1.0 s)", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold")
        ax_m.set_ylabel("Confirmed Targets", color="#16a34a", fontsize=8.5, fontweight="bold")
        ax_m2.set_ylabel("GCS Uncertainty Sum", color="#0284c7", fontsize=8.5, fontweight="bold")
        ax_m.tick_params(colors=TEXT_MUTED, labelsize=7.5)
        ax_m2.tick_params(axis="y", colors="#0284c7", labelsize=7.5)
        ax_m.grid(color=GRID_COLOR, lw=0.75, ls="--")
        for sp in (*ax_m.spines.values(), *ax_m2.spines.values()):
            sp.set_color(BORDER_SUBTLE)
        pt_kw = {"marker": "o", "ms": 4.5} if len(frames) == 1 else {}
        line_tgt, = ax_m.plot([], [], color="#16a34a", lw=2.3, label="Confirmed Targets", **pt_kw)
        line_unc, = ax_m2.plot([], [], color="#0284c7", lw=2.0, ls="-.", label="GCS Uncertainty", **pt_kw)
        ax_m.legend(
            [line_tgt, line_unc], [line_tgt.get_label(), line_unc.get_label()],
            loc="upper left", facecolor=BG_AX, edgecolor=BORDER_SUBTLE,
            labelcolor=TEXT_PRIMARY, fontsize=7.8, framealpha=0.94,
        )
        ax_m.set_title("Live Rollout Telemetry (Deterministic Best Actor)",
                       color=TEXT_PRIMARY, fontsize=9.6, fontweight="bold", pad=6)

        fig.suptitle(
            f"2D NVIDIA Warp Rollout  |  {label}  "
            f"(Best Step {bundle.get('best_step') if bundle.get('best_step') is not None else '?'}  •  SHA256 {str(bundle.get('ckpt_sha256') or 'unknown')[:12]}  •  Seed {eval_seed})",
            color=TEXT_PRIMARY, fontsize=13.0, fontweight="bold", y=0.965,
        )
        hud = fig.text(
            0.5, 0.910, "", color=TEXT_PRIMARY, fontsize=8.8, ha="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_AX, edgecolor=BORDER_SUBTLE, lw=0.9),
        )
        fig.text(0.5, 0.016, f"{_test_ref_str(bundle)}   |   Physics Digest: {phys_digest}",
                 color=TEXT_MUTED, fontsize=7.8, ha="center")

        txy = txy_init
        blackouts = valid_blackouts
        sc_un = ax2d.scatter([], [], color="#ea580c", marker="^", s=30, edgecolors="#7c2d12", lw=0.4, alpha=0.95, zorder=7)
        sc_ok = ax2d.scatter([], [], color="#16a34a", marker="*", s=82, edgecolors="#052e16", lw=0.45, zorder=8)
        trails, pts, links, fov_patches, blk_warn = [], [], [], [], []
        for u in range(6):
            c = UAV_COLORS[u]
            fp = Circle((0.0, 0.0), fov_r, fc=c, ec=c, lw=1.0, alpha=0.18, zorder=5)
            fp.set_visible(False)
            ax2d.add_patch(fp)
            fov_patches.append(fp)
            trails.append(ax2d.plot([], [], color=c, lw=1.4, alpha=0.78, zorder=7)[0])
            pts.append(ax2d.plot([], [], marker="o", ms=6.0, color=c, mec="#0f172a", mew=0.65, ls="", zorder=9)[0])
            blk_warn.append(ax2d.plot([], [], marker="o", ms=11.0, mfc="none", mec="#dc2626", mew=1.8, ls="", zorder=10)[0])
            links.append(ax2d.plot([], [], lw=1.7, alpha=0.92, zorder=8)[0])

        w_px, h_px = fig.canvas.get_width_height()
        cw, ch = w_px - (w_px % 2), h_px - (h_px % 2)
        if cw < 2 or ch < 2:
            raise ValueError(f"render_single_2d_video: canvas too small ({cw}x{ch}) for dpi={dpi}")
        hist_t: List[int] = []
        hist_tgt: List[float] = []
        hist_unc: List[float] = []
        pos_hist = _build_pos_hist(frames)
        with tempfile.TemporaryFile() as err_f:
            proc = None
            had_exc = False
            try:
                proc = _open_ffmpeg(ffmpeg, cw, ch, fps, out_mp4, err_f)
                for idx, fr in enumerate(frames):
                    t_i = steps_seq[idx]
                    hist_t.append(t_i)
                    hist_tgt.append(_finite_in(fr.get("confirmed_count"), 0.0, 1e9))
                    hist_unc.append(_finite_in(fr.get("unc_sum"), 0.0, 1e12))
                    im_u.set_data(_as_gcs_u_2d(fr.get("gcs_u")))
                    ok = _as_confirmed_mask(fr.get("confirmed_mask"), txy.shape[0])
                    fin_t = np.isfinite(txy[:, 0]) & np.isfinite(txy[:, 1])
                    un, ok_f = (~ok) & fin_t, ok & fin_t
                    sc_un.set_offsets(txy[un] if un.any() else np.empty((0, 2)))
                    sc_ok.set_offsets(txy[ok_f] if ok_f.any() else np.empty((0, 2)))
                    i0 = max(0, idx - 40)
                    pos = _as_pos_xy(fr.get("pos_xy"))
                    dest = _as_dest_int(fr.get("dest"))
                    n_u = min(6, pos.shape[0], pos_hist.shape[1])
                    for u in range(n_u):
                        px, py = float(pos[u, 0]), float(pos[u, 1])
                        if not (np.isfinite(px) and np.isfinite(py)):
                            fov_patches[u].set_visible(False)
                            trails[u].set_data([], [])
                            pts[u].set_data([], [])
                            blk_warn[u].set_data([], [])
                            links[u].set_data([], [])
                            continue
                        fov_patches[u].set_visible(fov_r > 0.0)
                        if fov_r > 0.0:
                            fov_patches[u].center = (px, py)
                        tx_h, ty_h = pos_hist[i0 : idx + 1, u, 0], pos_hist[i0 : idx + 1, u, 1]
                        fin = np.isfinite(tx_h) & np.isfinite(ty_h)
                        trails[u].set_data(np.where(fin, tx_h, np.nan), np.where(fin, ty_h, np.nan))
                        pts[u].set_data([px], [py])
                        in_blk = any(math.hypot(px - bx, py - by) <= br for bx, by, br in blackouts)
                        if in_blk:
                            blk_warn[u].set_data([px], [py])
                        else:
                            blk_warn[u].set_data([], [])
                        d_u = int(dest[u]) if u < dest.size else -1
                        if d_u == 6:
                            links[u].set(color="#16a34a", ls="-"); links[u].set_data([px, 0.0], [py, 0.0])
                        elif 0 <= d_u < n_u and d_u != u:
                            qx, qy = float(pos[d_u, 0]), float(pos[d_u, 1])
                            if np.isfinite(qx) and np.isfinite(qy):
                                links[u].set(color="#0284c7", ls="--")
                                links[u].set_data([px, qx], [py, qy])
                            else:
                                links[u].set_data([], [])
                        else:
                            links[u].set_data([], [])
                    for u in range(n_u, 6):
                        fov_patches[u].set_visible(False)
                        trails[u].set_data([], [])
                        pts[u].set_data([], [])
                        blk_warn[u].set_data([], [])
                        links[u].set_data([], [])
                    line_tgt.set_data(hist_t, hist_tgt); line_unc.set_data(hist_t, hist_unc)
                    g_off = _safe_int(fr.get("gcs_offered", 0), 0)
                    g_rx = _safe_int(fr.get("gcs_received", 0), 0)
                    pdr = (100.0 * (g_rx / g_off)) if g_off > 0 else 0.0
                    hud.set_text(
                        f"Step {t_i:3d}/{step_max}   |   Return: {_safe_float(fr.get('cum_return')):+8.1f}   |   "
                        f"Confirmed: {_safe_int(fr.get('confirmed_count')):2d}/{n_targets}   |   GCS Unc: {_safe_float(fr.get('unc_sum')):5.1f}   |   "
                        f"Cum Viol: {_format_viol(fr)}   |   GCS RX/Off: {g_rx}/{g_off} ({pdr:4.1f}%)"
                    )
                    fig.canvas.draw()
                    rgb = np.asarray(fig.canvas.buffer_rgba())[:ch, :cw, :3]
                    if rgb.shape != (ch, cw, 3) or proc.stdin is None:
                        raise RuntimeError(f"Unexpected 2D frame shape: {rgb.shape} != {(ch, cw, 3)}")
                    proc.stdin.write(rgb.tobytes())
            except BaseException:
                had_exc = True
                raise
            finally:
                if proc is not None:
                    _close_ffmpeg(proc, err_f, "2D single", had_exc, out_mp4)
    finally:
        plt.close(fig)
    return True
