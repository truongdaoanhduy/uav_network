"""V128 scenario-first counterexamples and provenance tests.

Tests are deliberately **not** a scientific-freeze certificate.
They exercise source functions to refute unjustified action/DS claims.
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path

from zhang_xue.belief.dempster_shafer import (
    counts_to_canonical_ds_stable,
    fuse_raw_provenance_counts,
)
from zhang_xue.communication.common import GCS_POS_M, ACTOR_N, GCS_ID
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml'
PILOT = ROOT / 'outputs/v127_audit_and_action_pilot/V127_ACTION_PILOT_CRN_RESULTS.json'
REGISTRY = ROOT / 'outputs/v127_audit_and_action_pilot/V127_CONSOLIDATED_CONFLICTS_C01_C102.json'

class TestV128ScenarioEvidence(unittest.TestCase):
    def test_wide_mf_060_cannot_force_narrow_with_repeated_evidence(self):
        masses = [counts_to_canonical_ds_stable(n, 0, 0.60, 0.60) for n in range(1, 6)]
        self.assertLess(masses[1][0], 0.90)
        self.assertGreater(masses[2][0], 0.90)
        self.assertAlmostEqual(masses[2][0], 0.936)
        self.assertLess(masses[2][2], 0.20)  # passes BOTH confirmation criteria

    def test_same_positive_packet_from_two_origins_can_overconfirm_with_sum(self):
        summed = fuse_raw_provenance_counts([1, 1], [0, 0], [1, 1], mode='sum', mf=0.8, me=0.8)
        maxed = fuse_raw_provenance_counts([1, 1], [0, 0], [1, 1], mode='zhang_max', mf=0.8, me=0.8)
        self.assertGreater(summed[0], 0.90)
        self.assertLess(maxed[0], 0.90)
        self.assertAlmostEqual(summed[0], 0.96)
        # This constructed witness does NOT prove empirical correlation.

    def test_pilot_3seeds_has_no_raw_per_seed_trials(self):
        d = json.loads(PILOT.read_text())
        self.assertEqual(d['seeds'], [44, 45, 46])
        self.assertEqual(d['steps'], 300)
        self.assertNotIn('raw_runs', d)
        self.assertNotIn('per_seed_rows', d)
        self.assertEqual(d['exp2_speed_coupled_sensing_0_extra_dim']['adaptive_dwell_speed']['fp_ever'], 0.0)

    def test_gcs_is_fixed_antenna_and_not_a_learned_seventh_uav(self):
        self.assertEqual(ACTOR_N, 6)
        self.assertEqual(GCS_ID, 6)
        self.assertEqual(GCS_POS_M, (50.0, 50.0, 15.0))

    def test_registry_exactly_102_ids_and_mutually_exclusive_buckets(self):
        d=json.loads(REGISTRY.read_text())
        rows=d['conflicts']
        self.assertEqual(set(x['id'] for x in rows), {f'C{i:02d}' for i in range(1, 103)})
        self.assertEqual(sum(d['bucket_counts'].values()), 102)
        from collections import Counter
        self.assertEqual(dict(Counter(x['v127_bucket'] for x in rows)), d['bucket_counts'])

    def test_c101_cpu_gpu_nonfinite_or_negative_reward_is_rejected(self):
        for key in ('r_tp', 'r_fp', 'fp_hold', 'w_loc_team', 'w_p2p', 'w_aoi', 'w_blocked_motion'):
            for value in (-0.01, math.nan, math.inf):
                with self.subTest(system='cpu', key=key, value=value):
                    with self.assertRaises(ValueError):
                        EnvConfigV54(**{key:value})
        for key in ('r_tp','r_fp','fp_hold','safety_failure_penalty','w_aoi',
                    'w_loc_team','w_blocked_motion','lambda_b','continuous_aoi_penalty_w'):
            for value in (-0.01, math.nan, math.inf):
                with self.subTest(system='gpu_params', key=key, value=value):
                    with self.assertRaises(ValueError):
                        GPUWorldV79Params(**{key:value}).validate()

    def test_active_yaml_preserved(self):
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(),
                         '3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5')

if __name__=='__main__':
    unittest.main()
