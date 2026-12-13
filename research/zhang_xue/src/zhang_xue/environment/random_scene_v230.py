"""V230 research-only procedural map; no baseline geometry is mutated.

Generator rules: each building has radius 45m and random height 70-80m.
Centers are drawn from interior 50m grid cells with rejection to keep:
- 115m clearance from fixed initial UAV coordinates (safe spawn),
- 120m between building centers,
- all footprints away from map borders.
Blackout centers are independent and can overlap buildings, but cannot cover an initial UAV.
Only GCS is at the exact (0,0,0) boundary, and is a fixed ground radio, not a UAV.
"""
from __future__ import annotations
import numpy as np
import math

SPAWNS_XY = tuple((90.0 + 120.0 * u, 110.0 + 30.0 * (u % 2)) for u in range(6))


def sample_launch_sector(
    rng: np.random.Generator, *, n_uavs: int = 6,
    gcs_xy: tuple[float, float] = (0.0, 0.0),
    radius_m: float = 200.0, min_separation_m: float = 50.0,
) -> np.ndarray:
    """Area-uniform quarter disk around corner GCS; collision candidates are rejected.

    Draw X and Y independently in [0,R], reject positions outside the
    quarter-disk or inside the 10m wall margin, and reject overlapping UAVs.
    This deliberately uses direct X/Y rejection, not polar/trigonometric draws.
    Accepted proposals are uniform over the valid launch footprint before
    pairwise separation conditioning. Both UAVs share the same flight altitude.
    This is NOT a 141.4m spacing rule and DOES NOT fix an angular formation.
    """
    if n_uavs != 6 or tuple(gcs_xy) != (0.0, 0.0) or radius_m not in (150.0, 200.0) or min_separation_m != 50.0:
        raise ValueError("V232 supports 6 UAV, GCS=(0,0), radius=200m, separation=50m")
    positions = np.empty((n_uavs, 2), dtype=np.float64)
    placed_all=False
    for _restart in range(100):
        completed=True
        for i in range(n_uavs):
            for attempt in range(4096):
                x = gcs_xy[0] + float(rng.uniform(0.0, radius_m))
                y = gcs_xy[1] + float(rng.uniform(0.0, radius_m))
                if (x-gcs_xy[0])**2 + (y-gcs_xy[1])**2 > radius_m**2:
                    continue
                # Shield has a 10m wall buffer, even at time zero.
                if x < 10.0 or y < 10.0 or x > 990.0 or y > 990.0:
                    continue
                # Compare quantized physical XY coordinates before accepting;
                # sub-float32 overlaps must ALSO be rejected, not a late failure.
                candidate = np.asarray((x,y),dtype=np.float32).astype(np.float64)
                if np.sum((candidate - np.asarray(gcs_xy,dtype=np.float64))**2) > radius_m**2:
                    continue
                if i and np.any(np.sum((positions[:i] - candidate)**2, axis=1) <= min_separation_m**2):
                    continue
                positions[i] = candidate
                break
            else:
                completed=False
                break
        if completed:
            placed_all=True
            break
    if not placed_all:
        raise RuntimeError(f"Could not place all six UAV inside the {radius_m:g}m GCS quarter-disk")
    # Float32 check matches GPU positions used by the shield.
    p32=positions.astype(np.float32)
    for i in range(n_uavs):
        for j in range(i):
            if (float(p32[i,0])-float(p32[j,0]))**2 + (float(p32[i,1])-float(p32[j,1]))**2 <= min_separation_m**2:
                raise RuntimeError("Launch placement too close after FP32 quantization")
    return positions


def generate_scene(rng: np.random.Generator, num_buildings: int = 10, num_blackouts: int = 5, *, randomize_sizes: bool = False, blackout_shape: str = "manhattan", spawn_xy: np.ndarray | None = None, obstacle_shape: str = "circle", blackout_radius_min_m: int = 60, blackout_radius_max_m: int = 110, scene_v240: bool = False, rect_building_height_m: float = 75.0):
    if obstacle_shape not in ("circle", "rectangle"):
        raise ValueError("invalid obstacle_shape")
    if obstacle_shape == "rectangle" and not randomize_sizes:
        raise ValueError("rectangular buildings require randomize_sizes")
    if blackout_shape not in ("manhattan", "circle", "circle_m"):
        raise ValueError("invalid blackout_shape")
    if blackout_shape in ("circle", "circle_m") and not randomize_sizes:
        raise ValueError("circle mode requires randomize_sizes")
    if blackout_shape == "circle_m" and not (type(blackout_radius_min_m) is int and type(blackout_radius_max_m) is int
                                           and 1 <= blackout_radius_min_m <= blackout_radius_max_m <= 500):
        raise ValueError("invalid metric blackout radius bounds")
    spawn = np.asarray(SPAWNS_XY if spawn_xy is None else spawn_xy, dtype=np.float64)
    if spawn.shape != (6,2) or not np.isfinite(spawn).all():
        raise ValueError("spawn_xy must contain six finite XY coordinates")
    building_layout_success=False
    for _building_restart in range(100 if scene_v240 else 1):
        buildings_ok=True
        buildings: list[tuple[float, ...]] = []
        for _ in range(num_buildings):
            if obstacle_shape == "rectangle":
                if scene_v240:
                    hx,hy=float(rng.integers(70,121))*.5,float(rng.integers(80,141))*.5
                else:
                    hx,hy=float(rng.integers(30,61)),float(rng.integers(25,56))
            else:
                radius=float(rng.integers(30,61)) if randomize_sizes else 45.0
                height=75.0 if randomize_sizes else None
                hx=hy=radius  # valid scene_v240 circular proposal bounds
            for _attempt in range(512):
                if scene_v240:
                    x=float(rng.uniform(hx+10.0,990.0-hx))
                    y=float(rng.uniform(hy+10.0,990.0-hy))
                else:
                    ix,iy=rng.integers(2,18,size=2)
                    x,y=(float(ix)+.5)*50.0,(float(iy)+.5)*50.0
                if obstacle_shape == "rectangle":
                    if scene_v240:
                        # Mirror preview contract: entire R150 launch region stays
                        # building-free, including a 10m margin around it.
                        dx0=max(x-hx,0.0)
                        dy0=max(y-hy,0.0)
                        if dx0*dx0+dy0*dy0 < 160.0**2:
                            continue
                    # Exact closest point to rectangle, plus 70m safe launch gap.
                    if any(max(abs(x-sx)-hx,0.)**2+max(abs(y-sy)-hy,0.)**2 < 70.**2
                           for sx,sy in spawn):
                        continue
                    # Keep a 35-m corridor between rectangular footprints.
                    gap=20.0 if scene_v240 else 35.0
                    if any(abs(x-bx)<hx+bxhw+gap and abs(y-by)<hy-bynh+gap
                           for bx,by,bxhw,bynh,*_ in buildings):
                        continue
                    rect = (x,y,hx,-hy)
                    buildings.append(rect if rect_building_height_m == 75.0 else (*rect, rect_building_height_m))
                else:
                    if scene_v240 and x*x + y*y < (160.0+radius)**2:
                        continue  # Mirror Warp GCS launch-radius exclusion for circles.
                    clearance=radius+70.0 if randomize_sizes else 115.0
                    if any((x-sx)**2+(y-sy)**2<clearance**2 for sx,sy in spawn):
                        continue
                    if any((x-bx)**2+(y-by)**2 < (max(120.0,radius+br+50.0) if randomize_sizes else 120.0)**2
                           for bx,by,br,_ in buildings):
                        continue
                    buildings.append((x,y,radius,height if randomize_sizes else float(rng.integers(70,81))))
                break
            else:
                buildings_ok=False
                break
        if buildings_ok:
            building_layout_success=True
            break
    if not building_layout_success:
        raise RuntimeError("Could not place all V234 buildings across layout restarts")
    blackouts: list[tuple[int,int]] = []
    blackout_success=False
    for _restart in range(100 if scene_v240 else 1):
        blackouts=[]
        layout_ok=True
        for _ in range(num_blackouts):
            radius = (int(rng.integers(blackout_radius_min_m, blackout_radius_max_m + 1))
                      if blackout_shape == "circle_m" else
                      (int(rng.integers(2, 5)) if randomize_sizes else 3))
            for _attempt in range(512):
                cx,cy = (int(q) for q in rng.integers(3,17,size=2))
                if any((cx,cy) == tuple(b[:2]) for b in blackouts):
                    continue
                if scene_v240:
                    x_m,y_m=(cx+.5)*50.,(cy+.5)*50.
                    r_m=float(radius if blackout_shape == "circle_m" else radius * 50)
                    if math.hypot(x_m,y_m)<150.0+r_m+5.0:
                        continue
                    if any((x_m-(old[0]+.5)*50.)**2 + (y_m-(old[1]+.5)*50.)**2 <
                           (r_m+float(old[2] if len(old)>2 else 3) * (1.0 if blackout_shape == 'circle_m' else 50.0))**2
                           for old in blackouts):
                        continue
                if blackout_shape in ("circle", "circle_m"):
                    x_m, y_m = (cx + 0.5) * 50.0, (cy + 0.5) * 50.0
                    radius_m = radius if blackout_shape == "circle_m" else radius * 50.0
                    if any((sx-x_m)**2 + (sy-y_m)**2 <= radius_m**2 for sx,sy in spawn):
                        continue
                elif any(abs(int(sx//50)-cx)+abs(int(sy//50)-cy) <= radius for sx,sy in spawn):
                    continue
                blackouts.append((cx,cy,radius) if randomize_sizes else (cx,cy))
                break
            else:
                layout_ok=False
                break
        if layout_ok:
            blackout_success=True
            break
    if not blackout_success:
        raise RuntimeError("Could not place all V230 blackout centers")
    return buildings,blackouts,3  # V157/V230 scalar fallback; V231 centers each carry their own radius
