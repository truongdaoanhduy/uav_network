"""V223 strict-baseline integrity, replay claims, and mathematical counterexamples.

Pure-stdlib, safe without CUDA; GPU claims come exclusively from saved Vast evidence.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent
ACTOR_SHA = "b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
SCENARIO_SHA = "8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"


class V223IntegrityTests(unittest.TestCase):
    def test_canonical_matd3_masac_bytes_unchanged(self):
        p = ROOT / "uav_network/algorithms/baselines/canonical_continuous.py"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), ACTOR_SHA)

    def test_original_scenario_bytes_unchanged(self):
        p = ROOT / "research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), SCENARIO_SHA)

    def test_new_scripts_parse_and_do_not_patch_canonical_source(self):
        for name in ("v223_launch.py", "v223_intervention_runner.py", "v223_critic_geometry.py"):
            p = ROOT / "scripts/gpu" / name
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        launcher = (ROOT / "scripts/gpu/v223_launch.py").read_text()
        self.assertIn("actor_lr=.0003", launcher)
        self.assertIn("policy_delay=2", launcher)
        self.assertIn("cuda_compact_fp32", launcher)
        self.assertIn("original_learner_and_V157_scenario_frozen", launcher)

    def test_reward_interventions_are_separately_identified_as_modified_mdp(self):
        wrapper = (ROOT / "scripts/gpu/v223_intervention_runner.py").read_text()
        self.assertIn("'command_l2','executed_accel_l2'", wrapper)
        self.assertIn("new_reward=rew-weight*cost", wrapper)
        launcher = (ROOT / "scripts/gpu/v223_launch.py").read_text()
        self.assertIn("modified_MDP=(a.cost!='none')", launcher)

    def test_existing_gpu_results_are_reproduced_not_conflated_with_baseline(self):
        names = (
            ("masac_v157_STRICT_T1000", "1000", 0.0, False),
            ("matd3_command_l2_L1_T240", "200", 1.0, True),
            ("matd3_command_l2_L10_T240", "200", 1.0, True),
            ("matd3_executed_accel_l2_L10_T240", "200", 1.0, True),
        )
        for name, step, sat_expected, mod in names:
            with self.subTest(name=name):
                d = json.loads((RUN / "gpu_evidence" / name / "V223_CAUSAL_RESULT.json").read_text())
                self.assertEqual(d["actor_probes"][step]["saturation"], sat_expected)
                self.assertEqual(d["modified_MDP"], mod)
                self.assertTrue(d["FP32"])
                self.assertEqual(d["training_seed"], 44)

    def test_relu_piecewise_linear_need_not_maximize_at_boundary(self):
        # Q(a) = -ReLU(a) - ReLU(-a) = -|a| has an interior maximum at a=0.
        relu = lambda x: max(0.0, x)
        q = lambda a: -relu(a) - relu(-a)
        self.assertGreater(q(0.0), q(-1.0))
        self.assertGreater(q(0.0), q(1.0))

    def test_adam_can_move_far_more_than_sgd_on_tiny_constant_gradient(self):
        # One first Adam step (bias corrected), NOT a theorem about full actor training.
        lr, g, eps = 3e-4, 2.36e-4, 1e-8
        adam_step = lr * g / (abs(g) + eps)
        sgd_step = lr * g
        self.assertGreater(adam_step, 1000.0 * sgd_step)
        self.assertLess(adam_step, lr + 1e-12)


    def test_full_t1000_reward_ablation_still_saturated_and_val100_completed(self):
        for name in ("matd3_command_l2_L10_T1000", "matd3_executed_accel_l2_L10_T1000"):
            with self.subTest(name=name):
                run = json.loads((RUN / "gpu_evidence" / name / "V223_CAUSAL_RESULT.json").read_text())
                val = json.loads((RUN / "gpu_evidence" / "val100" / f"val100_{name}.json").read_text())
                self.assertTrue(run["modified_MDP"])
                self.assertEqual(run["vector_steps"], 1000)
                self.assertEqual(run["updates"], 3492)
                self.assertEqual(run["actor_probes"]["1000"]["saturation"], 1.0)
                self.assertEqual(val["eval_seed"], 144044)
                self.assertEqual(val["episodes"], 100)
                self.assertTrue(val["val100_completed"])

    def test_v218_action_semantics_is_modified_mdp_and_no_matd3_cure(self):
        for algorithm in ("matd3", "masac"):
            name = f"{algorithm}_elliptical_T1000"
            with self.subTest(name=name):
                base = RUN / "gpu_evidence" / "v218_reference" / name
                meta = json.loads((base / "worker_command.json").read_text())
                run = json.loads((base / "V218_TRAINING_VERIFIED.json").read_text())
                self.assertEqual(meta["SHA256_original_algo"], ACTOR_SHA)
                self.assertEqual(meta["SHA256_frozen_V157"], SCENARIO_SHA)
                self.assertEqual(meta["intended_env_vars"]["UAV_V218_ACCEL_MODE"], "1")
                self.assertEqual(run["semantics"], 1)
                self.assertEqual(run["steps"], 1000)
                if algorithm == "matd3":
                    self.assertGreater(run["probe"]["1000"]["action_abs_gt_099"], 0.8)
                else:
                    self.assertEqual(run["probe"]["1000"]["action_abs_gt_099"], 0.0)


    def test_masac_longitudinal_val100_same_run_reward_vs_task_metrics(self):
        folder = RUN / "gpu_evidence" / "val100"
        p200 = json.loads((folder / "val100_masac_v157_STRICT_T200.json").read_text())
        p1000 = json.loads((folder / "val100_masac_v157_STRICT_T1000.json").read_text())
        self.assertEqual(p200["eval_seed"], p1000["eval_seed"])
        self.assertEqual(p200["episodes"], p1000["episodes"])
        self.assertNotEqual(p200["checkpoint"], p1000["checkpoint"])
        a, b = p200["metrics_mean"], p1000["metrics_mean"]
        self.assertLess(b["return"], a["return"])
        for key in ("local_target_discovery_pct", "gcs_delivery_pct", "team_coverage_pct"):
            self.assertGreater(b[key], a[key], key)
        for key in ("false_confirmed_cells", "safety_failed"):
            self.assertEqual(a[key], 0.0)
            self.assertEqual(b[key], 0.0)


if __name__ == "__main__":
    unittest.main()
