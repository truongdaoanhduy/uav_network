"""V156 user-facing step-count contract for V103 XY-only episodes.

Public API: --episode-steps is the maximum number of environment.step() calls
per episode. The Warp dataclass's legacy 'horizon' field is an internal bound,
NOT a second user-specified length. V103 has dt_s=1, so its safety_horizon_s
numerically equals the number of steps.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for import_dir in (ROOT, ROOT / "research/zhang_xue/src"):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))


def configured_episode_steps(scenario: Path) -> int:
    from zhang_xue.configuration.loader import load_scenario

    cfg = load_scenario(scenario)
    # CPU compares self.t (step counter) directly with safety_horizon_s; Warp
    # currently assumes one simulation second per environment step.
    if not math.isfinite(float(cfg.dt_s)) or abs(float(cfg.dt_s) - 1.0) > 1e-12:
        raise ValueError(
            f"{scenario}: dt_s={cfg.dt_s!r}; CPU/Warp episode-step parity requires dt_s=1.0"
        )
    value = float(cfg.safety_horizon_s)
    if not math.isfinite(value) or value < 1 or int(value) != value:
        raise ValueError(f"{scenario}: safety_horizon_s must be a positive integer step count")
    return int(value)


def resolve_episode_steps(scenario: Path, requested: int | None, scenario_overrides=()) -> int:
    if scenario_overrides:
        raise ValueError(
            "scenario-frozen run rejects runtime overrides; use an explicitly versioned "
            "scenario YAML for a different episode length or physics."
        )
    expected = configured_episode_steps(scenario)
    if requested is not None and requested != expected:
        raise ValueError(
            f"Episode step mismatch: YAML specifies {expected} step/episode but "
            f"--steps/--episode-steps requests {requested}. Step means the episode "
            f"horizon and must match the selected versioned scenario YAML."
        )
    return expected
