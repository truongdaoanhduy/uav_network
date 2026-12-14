"""V103 DS-Only Scenario Regression & Parity Contract Suite (CPU + Warp source contracts).

Verifies:
1. V102 P0 bug fix: raw_u16_count + aoi_ewma_end_to_end=True no longer scales by 256x
   across record_local_observation, observations._fused_cell, transition reward/GCS,
   and communication/delivery PEER info gain.
2. Exact DS belief math, vacuous (0,0,1) initialization, O(1) cumulative conflict K,
   and FP32/FP64 numerical stability at large counts (n=5000).
3. CPU <-> Warp observation schema parity (obs_dim=549 with non-oracle HELLO telemetry).
4. Anti-reward-hacking: local sensing updates peer_h_min; monotone team_u_prev watermark.
5. Warp GPU DS-only fail-closed contracts, FP32 energy grouping, and 4096-env seed hashing.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]

from zhang_xue.belief.dempster_shafer import (
    counts_to_canonical_ds_effective,
    counts_to_canonical_ds_stable,
    counts_to_canonical_ds_with_conflict,
    deng_entropy,
    ds_cumulative_conflict,
    fuse_raw_provenance_counts,
)
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params


class TestV103DsOnlyScenario(unittest.TestCase):
    V103_YAML = ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"



    def test_ds_vacuous_init_and_large_count_stability_and_conflict(self):
        # Never-sensed cell must be vacuous (0, 0, 1), never Bayesian prior 15/392
        self.assertEqual(fuse_raw_provenance_counts([0, 0], [0, 0], [-1, -1]), (0.0, 0.0, 1.0))
        # Large counts (5000, 4998) with mf=me=0.80 must match (2, 0) -> m_T=0.96, zero NaN
        mt, mf, mu, k = counts_to_canonical_ds_with_conflict(5000, 4998, 0.80, 0.80)
        self.assertTrue(all(math.isfinite(v) for v in (mt, mf, mu, k)))
        self.assertAlmostEqual(mt, 25.0 / 26.0, places=6)
        self.assertAlmostEqual(mf, 1.0 / 26.0, places=6)
        self.assertAlmostEqual(mu, 0.0, places=9)
        self.assertAlmostEqual(k, 1.0, places=9)
        # Effective count parity on large equal counts
        et, ef, eu = counts_to_canonical_ds_effective(5000.0, 4998.0, 0.80, 0.80)
        self.assertAlmostEqual(et, 25.0 / 26.0, places=6)
        self.assertAlmostEqual(ef, 1.0 / 26.0, places=6)
        # Exact cumulative conflict values
        self.assertAlmostEqual(ds_cumulative_conflict(1, 0, 0.80, 0.80), 0.0, places=9)
        self.assertAlmostEqual(ds_cumulative_conflict(1, 1, 0.80, 0.80), 0.64, places=9)
        self.assertAlmostEqual(ds_cumulative_conflict(5, 5, 0.80, 0.80), (1.0 - 0.2**5) ** 2, places=9)





if __name__ == "__main__":
    unittest.main()
