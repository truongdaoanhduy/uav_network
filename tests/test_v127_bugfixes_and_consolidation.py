"""V127 RED->GREEN regression gates for C19, C100, C101, C102 and canonical invariants."""
from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params

ROOT = Path(__file__).resolve().parents[1]
BASE_YAML = ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
RF_YAML = ROOT / "research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml"
EXPECTED_BASE_SHA = "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
EXPECTED_RF_SHA = "3ee084e793716baa9ea83d842af0b51345690fdb8156ab0e5c527739ad033b76"
EXPECTED_ALGO_FP = "96d57cd9c4b60679fe8f74eb0f8cb2d67ced12b9dbacec99858f8c9551ad1074"


class TestV127BugfixesAndConsolidation(unittest.TestCase):
    def test_c101_negative_and_nonfinite_reward_weights_rejected(self) -> None:
        # CPU EnvConfigV54 must reject negative reward weights fail-closed
        for key in ("w_loc_team", "w_p2p", "r_tp", "r_fp", "fp_hold", "w_aoi", "w_blocked_motion"):
            with self.assertRaises(ValueError, msg=f"EnvConfigV54 allowed negative {key}"):
                EnvConfigV54(**{key: -1.0})

        # GPUWorldV79Params must reject negative and non-finite reward weights fail-closed
        for key in (
            "r_tp", "r_fp", "fp_hold", "safety_failure_penalty",
            "w_aoi", "w_loc_team", "w_blocked_motion", "lambda_b", "continuous_aoi_penalty_w",
        ):
            with self.assertRaises(ValueError, msg=f"GPUWorldV79Params allowed negative {key}"):
                GPUWorldV79Params(**{key: -0.5}).validate()
            with self.assertRaises(ValueError, msg=f"GPUWorldV79Params allowed NaN {key}"):
                GPUWorldV79Params(**{key: math.nan}).validate()

    def test_c19_and_c100_rollout_obs_dim_and_safety_bit_telemetry(self) -> None:
        src = (ROOT / "scripts/gpu/run_v81_real_rollout.py").read_text(encoding="utf-8")
        # Must preserve legacy v77 string for test_v88_active_scope_lock.py
        self.assertIn("scenario_v77_nfz_multi_1km.yaml", src)
        # Must NOT hardcode + 4 for obs_dim; must compute from mask.shape[-1]
        self.assertNotIn('int(world.buffers["obs"].shape[-1]) + 4', src)
        self.assertIn('int(world.buffers["mask"].shape[-1])', src)
        # Must decode bits 16 and 32 in safety_failure_type_counts
        self.assertIn("invalid_action", src)
        self.assertIn("pair_2step_lookahead", src)

    def test_c100_shield_2step_lookahead_skips_depleted_pairs(self) -> None:
        src = (ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py").read_text(encoding="utf-8")
        idx = src.find("if phys_fail == 0:")
        self.assertGreater(idx, 0)
        block = src[idx : idx + 650]
        self.assertIn("if battery[e, u] <= 0.0 and battery[e, peer] <= 0.0:", block)

    def test_c102_mac_v67_updates_gcs_last_rx_us_on_out_of_order_novel_evidence(self) -> None:
        src = (ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py").read_text(encoding="utf-8")
        # Must update gcs_last_rx_us whenever rx == dims.gcs_id and new_info != 0 (matching CPU gcs_last_novel_rx_us)
        self.assertIn("if new_info != 0:", src)
        self.assertNotIn(
            "if rx == dims.gcs_id and (gen > int(s.gcs_latest[e, cid]) or (gen == int(s.gcs_latest[e, cid]) and new_info != 0)):",
            src,
        )

    def test_v127_canonical_invariants_preserved(self) -> None:
        self.assertEqual(hashlib.sha256(BASE_YAML.read_bytes()).hexdigest(), EXPECTED_BASE_SHA)
        self.assertEqual(hashlib.sha256(RF_YAML.read_bytes()).hexdigest(), EXPECTED_RF_SHA)
        all_algo_files = sorted((ROOT / "uav_network/algorithms").rglob("*.py"))
        # V154: preserve SHA fingerprint of the EXACT 30 original sources;
        # five opt-in experiment variants are explicitly allowlisted, never imported as baseline.
        optional = {"v145_masked_continuous.py", "v147_masked_continuous.py", "v149_masked_continuous.py", "v149_per_coordinate_adam.py", "v152_canonical_power.py"}
        self.assertEqual({p.name for p in all_algo_files if p.name in optional}, optional)
        algo_files = [p for p in all_algo_files if p.name not in optional]
        self.assertEqual(len(algo_files), 30)
        h = hashlib.sha256()
        for f in algo_files:
            fh = hashlib.sha256(f.read_bytes()).hexdigest()
            h.update(f"{f.relative_to(ROOT).as_posix()}:{fh}\n".encode())
        self.assertEqual(h.hexdigest(), EXPECTED_ALGO_FP)


if __name__ == "__main__":
    unittest.main()
