"""Shared Light-Studio 3D tactical arena renderer (clean DS floor, glass buildings, 3D FOV cones & No-RF domes)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# High-contrast Light-Studio palette (IEEE / scientific figure clarity)
BG_FIG = "#f8fafc"
BG_AX = "#ffffff"
TEXT_PRIMARY = "#0f172a"
TEXT_MUTED = "#475569"
BORDER_SUBTLE = "#cbd5e1"
GRID_COLOR = "#e2e8f0"

# Distinct high-contrast UAV colors on light background
UAV_COLORS = ("#0284c7", "#db2777", "#d97706", "#7c3aed", "#ea580c", "#0d9488")

# Calm glacier-blue uncertainty colormap: u=0 (explored) -> clean white/mint, u=1 (unexplored) -> soft sky blue
UNC_CMAP = LinearSegmentedColormap.from_list(
    "v425_light_unc",
    [
        (0.00, "#ffffff"),
        (0.25, "#f0fdf4"),
        (0.55, "#dbeafe"),
        (0.85, "#93c5fd"),
        (1.00, "#60a5fa"),
    ],
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (bool, np.bool_)) or (isinstance(val, np.ndarray) and val.size == 1 and isinstance(val.item(), (bool, np.bool_))): return default
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _filter_buildings(scene: Dict[str, Any], need_h: bool = False) -> List[Tuple[float, ...]]:
    out: List[Tuple[float, ...]] = []
    min_len = 5 if need_h else 4
    for b in (raw if isinstance(scene, dict) and isinstance((raw := scene.get("buildings")), (list, tuple, np.ndarray)) and getattr(raw, "ndim", 1) > 0 else ()):
        if not isinstance(b, (list, tuple, np.ndarray)) or getattr(b, "ndim", 1) == 0 or len(b) < min_len:
            continue
        try:
            vals = tuple(_safe_float(b[i], float("nan")) for i in range(min_len))
        except (TypeError, ValueError, OverflowError):
            continue
        if all(np.isfinite(v) for v in vals) and 0.0 < vals[2] <= 1e4 and 0.0 < vals[3] <= 1e4 and (not need_h or 0.0 < vals[4] <= 1e4):
            out.append(vals)
    return out


def _filter_blackouts(scene: Dict[str, Any]) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    for item in (raw if isinstance(scene, dict) and isinstance((raw := scene.get("blackouts")), (list, tuple, np.ndarray)) and getattr(raw, "ndim", 1) > 0 else ()):
        if not isinstance(item, (list, tuple, np.ndarray)) or getattr(item, "ndim", 1) == 0 or len(item) < 3:
            continue
        try:
            bx, by, br = (_safe_float(item[i], float("nan")) for i in range(3))
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(bx) and np.isfinite(by) and np.isfinite(br) and 0.0 < br <= 1e4:
            out.append((bx, by, br))
    return out


def _as_gcs_u_2d(gcs_u: Any) -> np.ndarray:
    arr = np.asarray(gcs_u, dtype=float)
    if arr.ndim == 1 and arr.size == 400:
        return arr.reshape(20, 20)
    if arr.ndim == 2 and arr.shape == (20, 20):
        return arr
    raise ValueError(f"Expected (20, 20) or 400-element gcs_u array, got shape {arr.shape}")


def _as_xy2(raw: Any, name: str) -> np.ndarray:
    if raw is None:
        return np.empty((0, 2), dtype=float)
    arr = np.asarray(raw, dtype=float)
    if arr.size == 0:
        return np.empty((0, 2), dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected {name} with shape (N, >=2), got {arr.shape}")
    return arr[:, :2]


def _as_pos_xy(raw_pos: Any) -> np.ndarray:
    return _as_xy2(raw_pos, "pos_xy")


def _as_targets_xy(raw: Any) -> np.ndarray:
    return _as_xy2(raw, "targets_xy")


def _build_pos_hist(frames: List[Dict[str, Any]]) -> np.ndarray:
    parsed = [_as_pos_xy(f.get("pos_xy") if isinstance(f, dict) else None) for f in frames]
    max_n = min(6, max((p.shape[0] for p in parsed), default=0))
    out = np.full((len(frames), max_n, 2), np.nan, dtype=float)
    for i, p in enumerate(parsed):
        k = min(max_n, p.shape[0])
        if k > 0:
            out[i, :k, :] = p[:k, :2]
    return out


def _as_confirmed_mask(raw: Any, n_targets: int) -> np.ndarray:
    if raw is None:
        return np.zeros(n_targets, dtype=bool)
    vals = np.asarray(raw, dtype=object).reshape(-1)
    if vals.shape[0] != n_targets:
        raise ValueError(f"confirmed_mask length {vals.shape[0]} != targets_xy count {n_targets}")
    out = np.zeros(n_targets, dtype=bool)
    for i, v in enumerate(vals):
        if isinstance(v, (bool, np.bool_)):
            out[i] = bool(v)
        elif isinstance(v, str):
            out[i] = v.strip().lower() in ("1", "true", "yes") or _safe_float(v, 0.0) != 0.0
        elif v is not None:
            out[i] = (int(v) != 0) if isinstance(v, (int, np.integer)) else (_safe_float(v, 0.0) != 0.0)
    return out


def _as_dest_int(raw: Any) -> np.ndarray:
    if raw is None:
        return np.empty(0, dtype=np.int32)
    vals = np.asarray(raw, dtype=object).reshape(-1)
    out = np.full(vals.shape[0], -1, dtype=np.int32)
    for i, v in enumerate(vals):
        if v is not None and not isinstance(v, (bool, np.bool_)):
            fv = _safe_float(v, float("nan"))
            if math.isfinite(fv) and fv.is_integer() and -2147483648 <= fv <= 2147483647:
                out[i] = int(fv)
    return out


def _lit_building_faces(
    cx: float, cy: float, hx: float, hy: float, h: float
) -> Tuple[List[List[Tuple[float, float, float]]], List[str]]:
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    z0 = 0.0
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, h), (x0, y0, h)],  # south
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, h), (x1, y0, h)],  # east
        [(x1, y1, z0), (x0, y1, z0), (x0, y1, h), (x1, y1, h)],  # north
        [(x0, y1, z0), (x0, y0, z0), (x0, y0, h), (x0, y1, h)],  # west
        [(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)],    # roof
    ]
    colors = ["#cbd5e1", "#94a3b8", "#64748b", "#94a3b8", "#e2e8f0"]
    return faces, colors


def _build_ground_tiles() -> List[List[Tuple[float, float, float]]]:
    tiles: List[List[Tuple[float, float, float]]] = []
    for row in range(20):
        y0, y1 = row * 50.0, (row + 1) * 50.0
        for col in range(20):
            x0, x1 = col * 50.0, (col + 1) * 50.0
            tiles.append([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])
    return tiles


def _build_cylinder_polys(
    bx: float, by: float, br: float, z0: float, z1: float, n_seg: int = 12
) -> Tuple[List[List[Tuple[float, float, float]]], List[Tuple[float, float, float]]]:
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    xs = bx + br * np.cos(ang)
    ys = by + br * np.sin(ang)
    wall_faces: List[List[Tuple[float, float, float]]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        wall_faces.append([
            (float(xs[i]), float(ys[i]), z0),
            (float(xs[j]), float(ys[j]), z0),
            (float(xs[j]), float(ys[j]), z1),
            (float(xs[i]), float(ys[i]), z1),
        ])
    base_disk = [(float(xs[i]), float(ys[i]), z0 + 0.4) for i in range(n_seg)]
    return wall_faces, base_disk


def _fov_cone_verts(
    px: float, py: float, z_uav: float, fov_r: float, cos_c: np.ndarray, sin_c: np.ndarray
) -> List[List[Tuple[float, float, float]]]:
    n = len(cos_c)
    gx = px + fov_r * cos_c
    gy = py + fov_r * sin_c
    z_g = 1.4
    apex = (px, py, z_uav)
    verts: List[List[Tuple[float, float, float]]] = []
    for i in range(n):
        j = (i + 1) % n
        verts.append([apex, (float(gx[i]), float(gy[i]), z_g), (float(gx[j]), float(gy[j]), z_g)])
    # Ground FOV footprint disk
    verts.append([(float(gx[i]), float(gy[i]), z_g) for i in range(n)])
    return verts


class Scene3DArtist:
    """Manages in-place Light-Studio 3D artists for one NVIDIA Warp multi-UAV tactical arena."""

    def __init__(self, ax, scene: Dict[str, Any], init_gcs_u: Any, compact: bool = False) -> None:
        self.ax = ax
        self.scene = scene = scene if isinstance(scene, dict) else {}
        self.compact = compact
        raw_fov = _safe_float(scene.get("fov_radius_m"), 0.0)
        self.fov_r = raw_fov if 0.0 < raw_fov <= 1e4 else 0.0
        raw_z = _safe_float(scene.get("uav_alt_m"), 60.0)
        self.z_uav = raw_z if 2.0 < raw_z <= 1e4 else 60.0
        self.cmap = UNC_CMAP
        self.theta = np.linspace(0.0, 2.0 * np.pi, 24 if compact else 36)
        self.cos_t, self.sin_t = np.cos(self.theta), np.sin(self.theta)
        self.cone_n = 8 if compact else 10
        cone_ang = np.linspace(0.0, 2.0 * np.pi, self.cone_n, endpoint=False)
        self.cone_cos, self.cone_sin = np.cos(cone_ang), np.sin(cone_ang)

        self.buildings = _filter_buildings(scene, need_h=True)
        self.blackouts = _filter_blackouts(scene)
        max_b_h = max((b[4] for b in self.buildings), default=0.0)
        z_raw = max(150.0, self.z_uav + 25.0, max_b_h + 15.0)
        z_max = float(np.ceil(z_raw / 10.0) * 10.0)
        ax.set_facecolor(BG_FIG)
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_zlim(0, z_max)
        # Intentional tactical overlay layering: keep floor behind buildings and UAV/FOV/RF readable
        if hasattr(ax, "computed_zorder"):
            ax.computed_zorder = False
        if hasattr(ax, "set_box_aspect"):
            ax.set_box_aspect((1.0, 1.0, 0.36))
        if compact:
            ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000]); ax.set_zticks([0, z_max * 0.5, z_max])
            ax.tick_params(colors=TEXT_MUTED, labelsize=6.2, pad=-2)
        else:
            ax.set_xlabel("X (m)", color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold", labelpad=4)
            ax.set_ylabel("Y (m)", color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold", labelpad=4)
            ax.set_zlabel("Altitude Z (m)", color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold", labelpad=4)
            ax.tick_params(colors=TEXT_MUTED, labelsize=7.8)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.95, 0.97, 0.99, 0.92))
            pane.set_edgecolor(BORDER_SUBTLE)
        ax.grid(True)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            if hasattr(axis, "_axinfo") and "grid" in axis._axinfo:
                axis._axinfo["grid"].update({"color": (0.80, 0.85, 0.90, 0.65), "linewidth": 0.45})

        # 1. Clean Light-Studio 3D ground DS uncertainty floor (400 tiles at z=0)
        self.floor_poly = Poly3DCollection(
            _build_ground_tiles(),
            edgecolors=(0.75, 0.82, 0.90, 0.45),
            linewidths=0.25,
            zsort="average",
            zorder=1,
        )
        self._set_floor_colors(init_gcs_u)
        ax.add_collection3d(self.floor_poly)

        # 2. Translucent red RF Blackout / No-Networking cylinders (filled walls + red ground zone + NO RF label)
        h_blk = max(2.0, min(z_max - 10.0, self.z_uav + 18.0))
        blk_walls: List[List[Tuple[float, float, float]]] = []
        blk_disks: List[List[Tuple[float, float, float]]] = []
        for bx, by, br in self.blackouts:
            walls, disk = _build_cylinder_polys(bx, by, br, 0.6, h_blk, n_seg=12 if compact else 16)
            blk_walls.extend(walls)
            blk_disks.append(disk)
            cx_ring = bx + br * self.cos_t
            cy_ring = by + br * self.sin_t
            ax.plot(cx_ring, cy_ring, np.full_like(self.theta, 1.2), color="#dc2626", lw=1.4 if not compact else 1.1, ls="--", alpha=0.92, zorder=3)
            ax.plot(cx_ring, cy_ring, np.full_like(self.theta, h_blk), color="#ef4444", lw=1.1 if not compact else 0.9, ls="-", alpha=0.78, zorder=5)
            if not compact:
                ax.text(
                    bx, by, h_blk + 5.0, "NO RF", color="#b91c1c", fontsize=7.6,
                    fontweight="bold", ha="center", va="bottom", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#fee2e2", edgecolor="#ef4444", alpha=0.88, lw=0.6),
                )
        if blk_disks:
            ax.add_collection3d(Poly3DCollection(
                blk_disks, facecolors=(0.94, 0.27, 0.27, 0.28), edgecolors="#dc2626",
                linewidths=0.6, zsort="average", zorder=2,
            ))
        if blk_walls:
            ax.add_collection3d(Poly3DCollection(
                blk_walls, facecolors=(0.94, 0.27, 0.27, 0.16), edgecolors=(0.86, 0.15, 0.15, 0.22),
                linewidths=0.35, zsort="average", zorder=4,
            ))

        # 3. Semi-transparent architectural glass 3D buildings (clear obstacles without hiding UAVs/FOV/blackouts)
        b_faces, b_cols = [], []
        for b in self.buildings:
            fs, cs = _lit_building_faces(*b)
            b_faces.extend(fs)
            b_cols.extend(cs)
        if b_faces:
            b_poly = Poly3DCollection(
                b_faces, facecolors=b_cols, edgecolors="#475569",
                linewidths=0.55 if not compact else 0.38, alpha=0.34, zsort="average", zorder=5,
            )
            ax.add_collection3d(b_poly)

        # 4. 3D GCS antenna tower at (0, 0)
        ax.plot([0.0, 0.0], [0.0, 0.0], [0.0, 34.0], color="#b45309", lw=2.6, zorder=11)
        ax.plot([0.0], [0.0], [36.0], color="#f59e0b", marker="D", ms=7.2 if compact else 9.8,
                mec="#0f172a", mew=0.9, ls="", zorder=12)
        ax.text(
            18, 18, 42, "GCS", color="#92400e", fontsize=7.0 if compact else 8.8,
            fontweight="bold", zorder=12,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#fef3c7", edgecolor="#f59e0b", alpha=0.92, lw=0.6),
        )

        # 5. Targets via public Line3D marker API
        self.line_un = ax.plot(
            [], [], [], color="#ea580c", marker="^", ms=5.0 if compact else 6.8,
            mec="#7c2d12", mew=0.5, ls="", zorder=6,
        )[0]
        self.line_ok = ax.plot(
            [], [], [], color="#16a34a", marker="*", ms=8.2 if compact else 11.0,
            mec="#052e16", mew=0.5, ls="", zorder=6,
        )[0]

        # 6. 6 UAV quadcopters, translucent 3D FOV cones + ground disks, trails, blackout warning halos & RF beams
        self.trails, self.drops, self.fov_rings, self.pts, self.arm1, self.arm2, self.links, self.blk_warn = (
            [] for _ in range(8)
        )
        self.targets_xy = _as_targets_xy(scene.get("targets_xy"))
        self.fov_cones: List[Poly3DCollection] = []
        self.cone_face_rgba: List[Tuple[float, float, float, float]] = []
        self.cone_edge_rgba: List[Tuple[float, float, float, float]] = []
        for u in range(6):
            c = UAV_COLORS[u]
            f_rgba = to_rgba(c, 0.17)
            e_rgba = to_rgba(c, 0.35)
            self.cone_face_rgba.append(f_rgba)
            self.cone_edge_rgba.append(e_rgba)
            # Solid translucent 3D FOV cone + ground footprint disk
            cone_poly = Poly3DCollection(
                [], facecolors=f_rgba, edgecolors=e_rgba,
                linewidths=0.35 if not compact else 0.25, zsort="average", zorder=7,
            )
            ax.add_collection3d(cone_poly)
            self.fov_cones.append(cone_poly)
            self.fov_rings.append(ax.plot([], [], [], color=c, lw=1.2 if compact else 1.5, alpha=0.92, zorder=7)[0])
            self.trails.append(ax.plot([], [], [], color=c, lw=1.2 if compact else 1.7, alpha=0.82, zorder=8)[0])
            self.drops.append(ax.plot([], [], [], color=c, lw=0.7, ls=":", alpha=0.55, zorder=7)[0])
            self.arm1.append(ax.plot([], [], [], color="#0f172a", lw=1.5 if compact else 2.0, alpha=0.95, zorder=10)[0])
            self.arm2.append(ax.plot([], [], [], color="#0f172a", lw=1.5 if compact else 2.0, alpha=0.95, zorder=10)[0])
            self.pts.append(ax.plot([], [], [], marker="o", ms=5.0 if compact else 6.8,
                                    color=c, mec="#0f172a", mew=0.8, ls="", zorder=11)[0])
            # Red warning ring/X shown when UAV is inside a No-RF blackout zone
            self.blk_warn.append(ax.plot([], [], [], marker="o", ms=9.5 if compact else 12.5,
                                         mfc="none", mec="#dc2626", mew=1.8, ls="", zorder=12)[0])
            self.links.append(ax.plot([], [], [], lw=1.6 if compact else 2.3, alpha=0.95, zorder=9)[0])

    def _set_floor_colors(self, gcs_u: Any) -> None:
        flat_u = _as_gcs_u_2d(gcs_u).reshape(-1)
        bad = ~np.isfinite(flat_u)
        rgba = self.cmap(np.clip(np.where(bad, 0.0, flat_u), 0.0, 1.0))
        rgba[:, 3] = np.where(bad, 0.0, 0.92)
        self.floor_poly.set_facecolor(rgba)

    def update(self, fr: Dict[str, Any], pos_hist: np.ndarray, idx: int, azim: float, elev: float = 29.0) -> None:
        fr = fr if isinstance(fr, dict) else {}; (u := fr.get("gcs_u")) is not None and self._set_floor_colors(u)
        txy = self.targets_xy
        ok = _as_confirmed_mask(fr.get("confirmed_mask"), txy.shape[0])
        fin_t = np.isfinite(txy[:, 0]) & np.isfinite(txy[:, 1])
        ux, uy, ox, oy = txy[(~ok) & fin_t, 0], txy[(~ok) & fin_t, 1], txy[ok & fin_t, 0], txy[ok & fin_t, 1]
        self.line_un.set_data_3d(ux, uy, np.full(ux.shape, 4.0, dtype=float))
        self.line_ok.set_data_3d(ox, oy, np.full(ox.shape, 6.0, dtype=float))

        pos_hist = np.asarray(pos_hist, dtype=float)
        if pos_hist.ndim != 3 or pos_hist.shape[0] == 0 or pos_hist.shape[2] < 2:
            raise ValueError(f"Expected pos_hist with shape (T>=1, N, >=2), got {pos_hist.shape}")
        idx = 0 if isinstance(idx, (bool, np.bool_)) else max(0, min(int(_safe_float(idx, 0.0)), pos_hist.shape[0] - 1))
        i0 = max(0, idx - 38)
        pos = _as_pos_xy(fr.get("pos_xy"))
        dest = _as_dest_int(fr.get("dest"))
        blackouts = self.blackouts
        arm = 16.0 if self.compact else 20.0
        _empty = np.empty(0, dtype=float)
        n_u = min(6, pos.shape[0], pos_hist.shape[1])
        for u in range(n_u):
            px, py = float(pos[u, 0]), float(pos[u, 1])
            if not (np.isfinite(px) and np.isfinite(py)):
                for arr in (self.trails[u], self.drops[u], self.fov_rings[u], self.arm1[u], self.arm2[u], self.pts[u], self.blk_warn[u], self.links[u]):
                    arr.set_data_3d(_empty, _empty, _empty)
                self.fov_cones[u].set_verts([])
                continue
            tx_h, ty_h = pos_hist[i0 : idx + 1, u, 0], pos_hist[i0 : idx + 1, u, 1]
            fin = np.isfinite(tx_h) & np.isfinite(ty_h)
            self.trails[u].set_data_3d(
                np.where(fin, tx_h, np.nan), np.where(fin, ty_h, np.nan),
                np.where(fin, self.z_uav, np.nan),
            )
            self.drops[u].set_data_3d([px, px], [py, py], [1.4, self.z_uav])
            if self.fov_r > 0.0:
                self.fov_rings[u].set_data_3d(
                    px + self.fov_r * self.cos_t, py + self.fov_r * self.sin_t, np.full_like(self.theta, 1.5)
                )
                self.fov_cones[u].set_verts(_fov_cone_verts(px, py, self.z_uav, self.fov_r, self.cone_cos, self.cone_sin))
                self.fov_cones[u].set_facecolor(self.cone_face_rgba[u])
                self.fov_cones[u].set_edgecolor(self.cone_edge_rgba[u])
            else:
                self.fov_rings[u].set_data_3d(_empty, _empty, _empty)
                self.fov_cones[u].set_verts([])
            self.arm1[u].set_data_3d([px - arm, px + arm], [py - arm, py + arm], [self.z_uav, self.z_uav])
            self.arm2[u].set_data_3d([px - arm, px + arm], [py + arm, py - arm], [self.z_uav, self.z_uav])
            self.pts[u].set_data_3d([px], [py], [self.z_uav])

            in_blk = any(math.hypot(px - bx, py - by) <= br for bx, by, br in blackouts)
            if in_blk:
                self.blk_warn[u].set_data_3d([px], [py], [self.z_uav])
            else:
                self.blk_warn[u].set_data_3d(_empty, _empty, _empty)

            d_u = int(dest[u]) if u < dest.size else -1
            if d_u == 6:
                self.links[u].set(color="#16a34a", ls="-")
                self.links[u].set_data_3d([px, 0.0], [py, 0.0], [self.z_uav, 36.0])
            elif 0 <= d_u < n_u and d_u != u:
                qx, qy = float(pos[d_u, 0]), float(pos[d_u, 1])
                if np.isfinite(qx) and np.isfinite(qy):
                    self.links[u].set(color="#0284c7", ls="--")
                    self.links[u].set_data_3d([px, qx], [py, qy], [self.z_uav, self.z_uav])
                else:
                    self.links[u].set_data_3d(_empty, _empty, _empty)
            else:
                self.links[u].set_data_3d(_empty, _empty, _empty)
        for u in range(n_u, 6):
            for arr in (self.trails[u], self.drops[u], self.fov_rings[u], self.arm1[u], self.arm2[u], self.pts[u], self.blk_warn[u], self.links[u]):
                arr.set_data_3d(_empty, _empty, _empty)
            self.fov_cones[u].set_verts([])

        if np.isfinite(e := _safe_float(elev, float("nan"))) and np.isfinite(a := _safe_float(azim, float("nan"))): self.ax.view_init(elev=e, azim=a)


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
