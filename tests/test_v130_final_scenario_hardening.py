"""V130 RED->GREEN hardening gates for C105-C110 (C39 tracker sync, DS-only Bayes guard,
Warp safety_reason/MAC cleanup, int32 horizon ceiling) and canonical invariants.
"""
from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import yaml

from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts
from zhang_xue.belief.ds_correlation_mitigation import DSCorrelationMitigator
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.environment.core import ZhangXue7NodePacketEnv
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params

ROOT = Path(__file__).resolve().parents[1]
BASE_YAML = ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
RF_YAML = ROOT / "research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml"
EXPECTED_BASE_SHA = "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
EXPECTED_RF_SHA = "3ee084e793716baa9ea83d842af0b51345690fdb8156ab0e5c527739ad033b76"
EXPECTED_ALGO_FP = "96d57cd9c4b60679fe8f74eb0f8cb2d67ced12b9dbacec99858f8c9551ad1074"


class TestV130FinalScenarioHardening(unittest.TestCase):
    def test_c105_episode_metrics_and_cpu_termination_reason_c39_sync(self) -> None:
        ep_src = (ROOT / "scripts/gpu/episode_metrics_v87.py").read_text(encoding="utf-8")
        self.assertIn('b["gcs_tp_active"]', ep_src)
        ro_src = (ROOT / "scripts/gpu/rollout_v82_contracts.py").read_text(encoding="utf-8")
        self.assertIn("current_active_gcs_delivery_pct", ro_src)
        # CPU info dict must expose Warp-compatible integer bitmask "termination_reason"
        cfg = EnvConfigV54(**yaml.safe_load(BASE_YAML.read_text(encoding="utf-8")))
        env = ZhangXue7NodePacketEnv(cfg)
        env.reset(seed=44)
        import numpy as np
        _, _, _, _, _, _, info = env.step(np.zeros((6, 2)), np.ones((6,), dtype=np.int32))
        self.assertIn("termination_reason", info)
        self.assertIsInstance(info["termination_reason"], int)

    def test_c107_ds_only_bayes_kernel_blocked_and_bounds_checked(self) -> None:
        with self.assertRaises(ImportError):
            import zhang_xue.gpu.kernels.mission_v91_bayesian  # noqa: F401
        with self.assertRaises(ValueError):
            fuse_raw_provenance_counts([-1, 2], [0, 0], [1, 1])
        mit = DSCorrelationMitigator(num_uavs=6, num_cells=400)
        with self.assertRaises(ValueError):
            mit.fused_cell(-1)
        with self.assertRaises(ValueError):
            mit.fused_cell(400)

    def test_c108_warp_safety_reason_clear_and_compact3_bounds(self) -> None:
        v93 = (ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v93_validation.py").read_text(encoding="utf-8")
        self.assertIn("safety_reason[e] = wp.uint8(0)", v93)
        inj = (ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py").read_text(encoding="utf-8")
        self.assertIn("act > 2", inj)

    def test_c109_warp_mac_max_retx_and_ttl_cleanup(self) -> None:
        ev_src = (ROOT / "research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py").read_text(encoding="utf-8")
        self.assertIn("s.frozen[e, r] = wp.uint8(0)", ev_src)
        self.assertIn("s.backoff_rem[e, r] = 0", ev_src)
        self.assertIn("s.route_dist[e, r, d] = wp.int8(127)", ev_src)

    def test_c110_warp_int32_horizon_ceiling_enforced(self) -> None:
        # D4-16: reserve 20s for packet TTL and HELLO timers before NEVER_US
        GPUWorldV79Params(horizon=900).validate()
        GPUWorldV79Params(horizon=1980).validate()
        for bad in (1981,1999,2000):
            with self.assertRaises(ValueError):
                GPUWorldV79Params(horizon=bad).validate()

    def test_v130_canonical_invariants_preserved(self) -> None:
        self.assertEqual(hashlib.sha256(BASE_YAML.read_bytes()).hexdigest(), EXPECTED_BASE_SHA)
        self.assertEqual(hashlib.sha256(RF_YAML.read_bytes()).hexdigest(), EXPECTED_RF_SHA)
        algo_files_all = sorted((ROOT / "uav_network/algorithms").rglob("*.py"))
        # V145/V147 add explicitly opt-in variants; preserve the frozen 30-file fingerprint.
        optional_variants = {"v145_masked_continuous.py", "v147_masked_continuous.py", "v149_masked_continuous.py", "v149_per_coordinate_adam.py", "v152_canonical_power.py"}
        extras = {f.name for f in algo_files_all if f.name in optional_variants}
        self.assertEqual(extras, optional_variants)
        algo_files = [f for f in algo_files_all if f.name not in optional_variants]
        self.assertEqual(len(algo_files), 30)
        h = hashlib.sha256()
        for f in algo_files:
            h.update(f"{f.relative_to(ROOT).as_posix()}:{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
        self.assertEqual(h.hexdigest(), EXPECTED_ALGO_FP)


if __name__ == "__main__":
    unittest.main()
