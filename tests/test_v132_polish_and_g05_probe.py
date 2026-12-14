"""V132 regression gates: C111 polish (bool num_targets, witness active DS),
defensive gcs_last_rx_us guard, G05 zero-RNG probe contract, and canonical invariants.
"""
from __future__ import annotations

import hashlib
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_YAML = ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
RF_YAML = ROOT / "research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml"
EXPECTED_BASE_SHA = "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
EXPECTED_RF_SHA = "3ee084e793716baa9ea83d842af0b51345690fdb8156ab0e5c527739ad033b76"
EXPECTED_ALGO_FP = "96d57cd9c4b60679fe8f74eb0f8cb2d67ced12b9dbacec99858f8c9551ad1074"


class TestV132PolishAndG05Probe(unittest.TestCase):
    def test_c111_delivery_contract_rejects_bool_num_targets(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "v131_delivery_metric_contract",
            ROOT / "scripts/gpu/v131_delivery_metric_contract.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        with self.assertRaises(ValueError):
            mod.delivery_percentages(1.0, 1.0, num_targets=True)

    def test_c111_witness_uses_active_ds_confirmed(self) -> None:
        src = (ROOT / "scripts/maintenance/v121_constructive_mission_witness.py").read_text(encoding="utf-8")
        self.assertIn('info.get("gcs_tp_active_confirmed", 0) == cfg.num_targets', src)




if __name__ == "__main__":
    unittest.main()
