#!/usr/bin/env python3
"""Run the UNMODIFIED V151 GPU trainer with read-only V214 diagnostic wrappers.

Invoke through v214_launch_probe.py.  No changes to learner update(), loss, RNG,
replay sampling, physics, reward, config, or evaluator.  Opt-in via this script.
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "research/zhang_xue/src"), str(ROOT / "scripts/gpu")):
    if p not in sys.path:
        sys.path.insert(0, p)
LOGDIR = Path(os.environ["V214_LOG_DIR"])
if not LOGDIR.is_dir():
    raise RuntimeError("V214_LOG_DIR directory does not exist")

from scripts.gpu.v214_readonly_probe import (
    GRAD_SNAPSHOTS, WORLD_SNAPSHOTS, critic_action_probe,
    shield_runtime_probe, emit_jsonl,
)
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3, IndependentBMMMASAC
from scripts.gpu.v213_ackermann_preg_ablation import AckermannPRegMATD3
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
import warp as wp


def install_learner_probe(cls):
    old = cls.update

    def probed_update(self, batch):
        # Strictly read-only: no .backward(), .step(), .sample(), model.train(), random.
        # Capture the same replay sample passed to the unchanged actual learner.
        out = old(self, batch)
        if self.updates in GRAD_SNAPSHOTS:
            row = critic_action_probe(self, batch)
            row["source"] = "live original learner post optimizer update on original replay minibatch"
            row["phase"] = "post_learner_update"
            emit_jsonl(LOGDIR / "critic_action_gradient.jsonl", row)
        return out

    cls.update = probed_update


for cls in (IndependentBMMMATD3, IndependentBMMMASAC, AckermannPRegMATD3):
    install_learner_probe(cls)

old_world_step = WarpParallelMissionV80.step


def probed_world_step(self, continuous, discrete):
    result = old_world_step(self, continuous, discrete)
    v214_count = getattr(self, "_v214_step", 0) + 1
    self._v214_step = v214_count
    if v214_count in WORLD_SNAPSHOTS:
        buf = self.buffers
        row = shield_runtime_probe(
            wp.to_torch(continuous),
            wp.to_torch(buf["candidates"]),
            wp.to_torch(buf["v_safe"]),
            wp.to_torch(buf["reward"]),
            float(self.params.v_max_mps),
        )
        row["vector_step"] = v214_count
        row["source"] = "live Warp V157 real action and post-shield velocity buffers"
        emit_jsonl(LOGDIR / "world_shield_layers.jsonl", row)
    return result


WarpParallelMissionV80.step = probed_world_step

if __name__ == "__main__":
    sys.argv[0] = str(ROOT / "scripts/gpu/run_v151_episode_rollout.py")
    runpy.run_path(str(ROOT / "scripts/gpu/run_v151_episode_rollout.py"), run_name="__main__")
