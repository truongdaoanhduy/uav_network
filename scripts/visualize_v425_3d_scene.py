"""Shared rich 3D tactical arena renderer (ground DS heatmap, lit buildings, 3D cones & domes)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import matplotlib as mpl
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

UAV_COLORS = ("#38bdf8", "#f472b6", "#facc15", "#a78bfa", "#fb923c", "#2dd4bf")


def _lit_building_faces(
    cx: float, cy: float, hx: float, hy: float, h: float
) -> Tuple[List[List[Tuple[float, float, float]]], List[str]]:
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    z0 = 0.0
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, h), (x0, y0, h)],  # south (lit)
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, h), (x1, y0, h)],  # east (mid)
        [(x1, y1, z0), (x0, y1, z0), (x0, y1, h), (x1, y1, h)],  # north (shadow)
        [(x0, y1, z0), (x0, y0, z0), (x0, y0, h), (x0, y1, h)],  # west (dark)
        [(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)],    # roof (bright)
    ]
    colors = ["#475569", "#3b495e", "#263244", "#1e293b", "#64748b"]
    return faces, colors


def _build_ground_tiles() -> List[List[Tuple[float, float, float]]]:
    tiles: List[List[Tuple[float, float, float]]] = []
    for row in range(20):
        y0, y1 = row * 50.0, (row + 1) * 50.0
        for col in range(20):
            x0, x1 = col * 50.0, (col + 1) * 50.0
            tiles.append([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])
    return tiles


class Scene3DArtist:
    """Manages in-place 3D artists for one NVIDIA Warp multi-UAV tactical arena."""

    def __init__(self, ax, scene: Dict[str, Any], init_gcs_u: np.ndarray, compact: bool = False) -> None:
        self.ax = ax
        self.scene = scene
        self.compact = compact
        self.fov_r = float(scene["fov_radius_m"])
        self.z_uav = float(scene["uav_alt_m"])
        self.cmap = mpl.colormaps["viridis_r"]
        self.theta = np.linspace(0.0, 2.0 * np.pi, 24 if compact else 32)
        self.cos_t, self.sin_t = np.cos(self.theta), np.sin(self.theta)
        self.cone_angles = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
        self.cone_cos, self.cone_sin = np.cos(self.cone_angles), np.sin(self.cone_angles)

        max_b_h = max((float(b[4]) for b in scene["buildings"]), default=0.0)
        z_max = max(150.0, self.z_uav + 25.0, max_b_h + 15.0)
        ax.set_facecolor("#0b1120")
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_zlim(0, z_max)
        if hasattr(ax, "computed_zorder"):
            ax.computed_zorder = False
        try:
            ax.set_box_aspect((1.0, 1.0, 0.34))
        except Exception:
            pass
        if compact:
            ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000]); ax.set_zticks([0, z_max * 0.5, z_max])
            ax.tick_params(colors="#64748b", labelsize=6, pad=-2)
        else:
            ax.set_xlabel("X (m)", color="#cbd5e1", fontsize=8.5, labelpad=3)
            ax.set_ylabel("Y (m)", color="#cbd5e1", fontsize=8.5, labelpad=3)
            ax.set_zlabel("Altitude Z (m)", color="#cbd5e1", fontsize=8.5, labelpad=3)
            ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.05, 0.08, 0.15, 0.92))
            pane.set_edgecolor("#1e293b")
        ax.grid(True)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            if hasattr(axis, "_axinfo") and "grid" in axis._axinfo:
                axis._axinfo["grid"].update({"color": (0x1E / 255, 0x29 / 255, 0x3B / 255, 0.5), "linewidth": 0.4})

        # 1. Live 3D ground DS uncertainty floor (400 tiles at z=0)
        self.floor_poly = Poly3DCollection(
            _build_ground_tiles(),
            edgecolors=(0.12, 0.18, 0.28, 0.25),
            linewidths=0.25,
            zsort="average",
            zorder=1,
        )
        self._set_floor_colors(init_gcs_u)
        ax.add_collection3d(self.floor_poly)

        # 2. Directional-lit 3D extruded buildings (flush at z0=0.0)
        b_faces, b_cols = [], []
        for b in scene["buildings"]:
            fs, cs = _lit_building_faces(*b)
            b_faces.extend(fs)
            b_cols.extend(cs)
        if b_faces:
            b_poly = Poly3DCollection(
                b_faces, facecolors=b_cols, edgecolors="#94a3b8",
                linewidths=0.45 if not compact else 0.3, alpha=0.88, zsort="average", zorder=4,
            )
            ax.add_collection3d(b_poly)

        # 3. 3D RF blackout cylinders (base ring + top ring + vertical ribs)
        h_blk = min(z_max - 5.0, self.z_uav + 12.0)
        for bx, by, br in scene["blackouts"]:
            cx_ring = bx + br * self.cos_t
            cy_ring = by + br * self.sin_t
            ax.plot(cx_ring, cy_ring, np.full_like(self.theta, 1.5), color="#ef4444", lw=1.0, ls="--", alpha=0.8, zorder=2)
            ax.plot(cx_ring, cy_ring, np.full_like(self.theta, h_blk), color="#f87171", lw=0.8, ls=":", alpha=0.55, zorder=5)
            for ang in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
                rx, ry = bx + br * np.cos(ang), by + br * np.sin(ang)
                ax.plot([rx, rx], [ry, ry], [1.5, h_blk], color="#ef4444", lw=0.55, alpha=0.35, zorder=5)

        # 4. 3D GCS antenna tower at (0, 0)
        ax.plot([0.0, 0.0], [0.0, 0.0], [0.0, 32.0], color="#facc15", lw=2.2, zorder=10)
        ax.plot([0.0], [0.0], [34.0], color="#facc15", marker="D", ms=6.8 if compact else 9.0,
                mec="#ffffff", mew=0.7, ls="", zorder=11)
        if not compact:
            ax.text(22, 22, 38, "GCS", color="#facc15", fontsize=8.5, fontweight="bold", zorder=11)

        # 5. Targets via public Line3D marker API (avoids private _offsets3d mutation)
        self.line_un = ax.plot(
            [], [], [], color="#fb923c", marker="^", ms=4.5 if compact else 6.0,
            mec="#431407", mew=0.35, ls="", zorder=3,
        )[0]
        self.line_ok = ax.plot(
            [], [], [], color="#4ade80", marker="*", ms=7.6 if compact else 10.0,
            mec="#052e16", mew=0.45, ls="", zorder=3,
        )[0]

        # 6. 6 UAV 3D quadcopters, trails, sensor FOV cones, and 1-hop RF beams
        self.trails, self.drops, self.fov_rings, self.pts, self.arm1, self.arm2, self.links = ([] for _ in range(7))
        self.cone_rays: List[List[Any]] = []
        for u in range(6):
            c = UAV_COLORS[u]
            self.trails.append(ax.plot([], [], [], color=c, lw=1.1 if compact else 1.6, alpha=0.82, zorder=8)[0])
            self.drops.append(ax.plot([], [], [], color=c, lw=0.55, ls=":", alpha=0.48, zorder=6)[0])
            self.fov_rings.append(ax.plot([], [], [], color=c, lw=0.75 if compact else 0.95, alpha=0.42, zorder=2)[0])
            self.arm1.append(ax.plot([], [], [], color="#e2e8f0", lw=1.3 if compact else 1.8, alpha=0.92, zorder=9)[0])
            self.arm2.append(ax.plot([], [], [], color="#e2e8f0", lw=1.3 if compact else 1.8, alpha=0.92, zorder=9)[0])
            self.pts.append(ax.plot([], [], [], marker="o", ms=4.6 if compact else 6.4,
                                    color=c, mec="#ffffff", mew=0.55, ls="", zorder=10)[0])
            self.links.append(ax.plot([], [], [], lw=1.2 if compact else 1.8, alpha=0.9, zorder=8)[0])
            rays_u = [ax.plot([], [], [], color=c, lw=0.5, alpha=0.22, zorder=6)[0] for _ in range(4)]
            self.cone_rays.append(rays_u)

    def _set_floor_colors(self, gcs_u: np.ndarray) -> None:
        flat_u = np.asarray(gcs_u, dtype=float).reshape(-1)
        if flat_u.size != 400:
            raise ValueError(f"Expected 400 GCS uncertainty cells (20x20), got {flat_u.size}")
        bad = ~np.isfinite(flat_u)
        rgba = self.cmap(np.clip(np.where(bad, 0.0, flat_u), 0.0, 1.0))
        rgba[:, 3] = np.where(bad, 0.0, 0.88)
        self.floor_poly.set_facecolor(rgba)

    def update(self, fr: Dict[str, Any], pos_hist: np.ndarray, idx: int, azim: float, elev: float = 29.0) -> None:
        self._set_floor_colors(fr["gcs_u"])
        txy = self.scene["targets_xy"]
        ok = np.asarray(fr["confirmed_mask"], dtype=bool)
        un = ~ok
        ux, uy, ox, oy = txy[un, 0], txy[un, 1], txy[ok, 0], txy[ok, 1]
        self.line_un.set_data_3d(ux, uy, np.full(ux.shape, 4.0, dtype=float))
        self.line_ok.set_data_3d(ox, oy, np.full(ox.shape, 6.0, dtype=float))

        idx = max(0, min(int(idx), len(pos_hist) - 1))
        i0 = max(0, idx - 38)
        pos, dest = fr["pos_xy"], fr["dest"]
        arm = 16.0 if self.compact else 20.0
        for u in range(6):
            px, py = float(pos[u, 0]), float(pos[u, 1])
            tx_h, ty_h = pos_hist[i0 : idx + 1, u, 0], pos_hist[i0 : idx + 1, u, 1]
            self.trails[u].set_data_3d(tx_h, ty_h, np.full(tx_h.shape, self.z_uav, dtype=float))
            self.drops[u].set_data_3d([px, px], [py, py], [1.5, self.z_uav])
            self.fov_rings[u].set_data_3d(
                px + self.fov_r * self.cos_t, py + self.fov_r * self.sin_t, np.full_like(self.theta, 1.8)
            )
            self.arm1[u].set_data_3d([px - arm, px + arm], [py - arm, py + arm], [self.z_uav, self.z_uav])
            self.arm2[u].set_data_3d([px - arm, px + arm], [py + arm, py - arm], [self.z_uav, self.z_uav])
            self.pts[u].set_data_3d([px], [py], [self.z_uav])
            for k in range(len(self.cone_angles)):
                gx = px + self.fov_r * float(self.cone_cos[k])
                gy = py + self.fov_r * float(self.cone_sin[k])
                self.cone_rays[u][k].set_data_3d([px, gx], [py, gy], [self.z_uav, 1.8])
            d_u = int(dest[u])
            if d_u == 6:
                self.links[u].set(color="#4ade80", ls="-")
                self.links[u].set_data_3d([px, 0.0], [py, 0.0], [self.z_uav, 34.0])
            elif 0 <= d_u < 6 and d_u != u:
                qx, qy = float(pos[d_u, 0]), float(pos[d_u, 1])
                self.links[u].set(color="#22d3ee", ls="--")
                self.links[u].set_data_3d([px, qx], [py, qy], [self.z_uav, self.z_uav])
            else:
                _e = np.empty(0, dtype=float)
                self.links[u].set_data_3d(_e, _e, _e)

        self.ax.view_init(elev=elev, azim=azim)
