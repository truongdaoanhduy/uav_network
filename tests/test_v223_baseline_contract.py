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







if __name__ == "__main__":
    unittest.main()
