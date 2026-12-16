"""Comprehensive End-to-End Verification Suite for V395 Unified FP32 MARL Stack.

Covers:
1. T3-LIMIT-07: Exact 2D Radial-Tanh Unit-Disk Jacobian (finite-difference check
   across r in [1e-6, 5.0] with max_abs_err < 1e-4, zero-NaN gradients at u=(0,0)
   and u=(50,0), plus CanonicalMASACFP32(xy_geometry="radial_disk") 5 updates).
2. T3-LIMIT-05: GpuRingReplayFP32 boundary ring telemetry (boundary_overflow_count,
   last_valid_sample_ratio, normal & overflow stress, reset, VRAM estimator, state_dict).
3. Normalization FP32: EmpiricalObsNormalizerFP32 & ReturnScaledRewardNormalizerFP32
   (strict FP32, Welford/Chan accuracy, masked updates, exclude_indices, done reset,
   state_dict/load_state_dict).
4. Unified Runner (unified_e2e_train_eval_2xt4.py):
   - --self-test for the two canonical algorithms (matd3, masac)
   - T3-LIMIT-06: Exact Checkpoint Save & Resume (6 steps uninterrupted vs 3 -> save ->
     --resume-from -> 3 steps) asserting exact actor/critic weight equality.
   - T3-LIMIT-04: Real Terminal Matured-PDR Eval verifying matured-PDR, AoI, coverage,
     energy, and collision keys are populated cleanly.

Implementation is split into nearby support modules; test node IDs stay here.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines_clean._v420_unified_tests_support import *
from baselines_clean._v420_unified_tests_cases_1 import *
from baselines_clean._v420_unified_tests_cases_2 import *
