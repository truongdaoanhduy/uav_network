"""One Warp world per wave: contiguous, disjoint checkpoint evaluation lanes.

A group of 100 slots maps ONE frozen model checkpoint to 100 independent
worlds.  In a 4096-slot world group 41 gets 96 slots, never 100.
Different checkpoints get DIFFERENT scenario seeds/lane IDs: this is an
unpaired diagnostic throughput view, NOT statistically paired selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class PoolGroup:
    checkpoint: Path
    wave: int
    rank: int
    start: int
    end: int

    @property
    def count(self) -> int:
        return self.end - self.start

    @property
    def user_slot_range(self):
        """1-indexed inclusive end, for user-facing logs."""
        return [self.start + 1, self.end]


def plan_waves(checkpoints: Sequence[Path], *, capacity: int = 4096,
               group_size: int = 100) -> list[list[PoolGroup]]:
    paths = [Path(p) for p in checkpoints]
    if not paths:
        raise ValueError("At least one checkpoint is required")
    if capacity < 1 or group_size < 1 or group_size > capacity:
        raise ValueError("Invalid evaluation capacity/group size")
    if len({str(p.resolve()) for p in paths}) != len(paths):
        raise ValueError("Duplicate checkpoint would bias allocated cohort")
    waves: list[list[PoolGroup]] = []
    remaining = paths[:]
    rank = 0
    while remaining:
        wave: list[PoolGroup] = []
        cursor = 0
        while remaining and cursor < capacity:
            path = remaining.pop(0)
            end = min(capacity, cursor + group_size)
            wave.append(PoolGroup(path, len(waves), rank, cursor, end))
            rank += 1
            cursor = end
        waves.append(wave)
    return waves


def plan_as_json(waves):
    return [{
        "wave": i,
        "capacity": max(g.end for g in groups),
        "groups": [{
            "checkpoint": str(g.checkpoint),
            "checkpoint_index": g.rank + 1,
            "env_start_1based": g.start + 1,
            "env_end_1based_inclusive": g.end,
            "episodes_allocated": g.count,
            "paired_scenario_comparison": False,
        } for g in groups],
    } for i, groups in enumerate(waves)]
