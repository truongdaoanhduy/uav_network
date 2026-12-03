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

SPAWNS_XY = tuple((90.0 + 120.0 * u, 110.0 + 30.0 * (u % 2)) for u in range(6))


def generate_scene(rng: np.random.Generator, num_buildings: int = 10, num_blackouts: int = 5, *, randomize_sizes: bool = False, blackout_shape: str = "manhattan"):
    if blackout_shape not in ("manhattan", "circle"):
        raise ValueError("invalid blackout_shape")
    if blackout_shape == "circle" and not randomize_sizes:
        raise ValueError("circle mode requires randomize_sizes")
    buildings: list[tuple[float,float,float,float]] = []
    for _ in range(num_buildings):
        radius = float(rng.integers(30, 61)) if randomize_sizes else 45.0
        height = 75.0 if randomize_sizes else None
        for _attempt in range(512):
            ix, iy = rng.integers(2, 18, size=2)
            x, y = (float(ix) + 0.5) * 50.0, (float(iy) + 0.5) * 50.0
            clearance = radius + 70.0 if randomize_sizes else 115.0
            if any((x-sx)**2 + (y-sy)**2 < clearance**2 for sx,sy in SPAWNS_XY):
                continue
            if any((x-bx)**2 + (y-by)**2 < (max(120.0, radius+br+50.0) if randomize_sizes else 120.0)**2
                   for bx,by,br,_ in buildings):
                continue
            buildings.append((x,y,radius,height if randomize_sizes else float(rng.integers(70,81))))
            break
        else:
            raise RuntimeError("Could not place all V230 buildings; do not silently use an invalid geometry")
    blackouts: list[tuple[int,int]] = []
    for _ in range(num_blackouts):
        radius = int(rng.integers(2, 5)) if randomize_sizes else 3
        for _attempt in range(512):
            cx,cy = (int(q) for q in rng.integers(3,17,size=2))
            if any((cx,cy) == tuple(b[:2]) for b in blackouts):
                continue
            if blackout_shape == "circle":
                x_m, y_m = (cx + 0.5) * 50.0, (cy + 0.5) * 50.0
                if any((sx-x_m)**2 + (sy-y_m)**2 <= (radius*50.0)**2 for sx,sy in SPAWNS_XY):
                    continue
            elif any(abs(int(sx//50)-cx)+abs(int(sy//50)-cy) <= radius for sx,sy in SPAWNS_XY):
                continue
            blackouts.append((cx,cy,radius) if randomize_sizes else (cx,cy))
            break
        else:
            raise RuntimeError("Could not place all V230 blackout centers")
    return buildings,blackouts,3  # V157/V230 scalar fallback; V231 centers each carry their own radius
