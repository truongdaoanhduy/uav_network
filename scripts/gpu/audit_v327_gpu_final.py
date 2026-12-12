#!/usr/bin/env python3
"""V327 GPU verification handoff (NO GPU provisioning).

Runs the inherited pinned UavNetSim source/CUDA parity and the V327
CPU-confirmed DSDV waiting-list, 200-slot FIFO, 8-slot six-UAV ACK bound,
HELLO telemetry and common-random-tape regressions on CPU+CUDA where
parametrized. Strictly an integration audit, NOT 20k-episode convergence.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.gpu import audit_v326_gpu_final as previous
from zhang_xue.gpu.state_v67 import DSDV_CTRL_CAP,SOURCE_PHY_ACK_CAP

ADDED_V327_TESTS=(
    "tests/test_v327_dsdv_fifo_source_capacity.py",
    "tests/test_v327_dsdv_waiting_deadline_source_parity.py",
    "tests/test_v327_hello_telemetry_actor_ablation.py",
    "tests/test_v327_phy_ack_six_uav_bound.py",
    "tests/test_v327_rng_common_random_simpy_parity.py",
    "tests/test_v327_waiting_same_timestamp_order.py",
)

def main() -> int:
    # Never make any output artifact or rent a GPU before inherited preflight.
    if DSDV_CTRL_CAP!=200 or SOURCE_PHY_ACK_CAP!=8:
        raise RuntimeError("V327 source capacity profile changed; CPU audit invalid")
    if any(x in previous.EXTRA_TESTS for x in ADDED_V327_TESTS):
        raise RuntimeError("V327 GPU tests already registered")
    previous.EXTRA_TESTS=tuple(previous.EXTRA_TESTS)+ADDED_V327_TESTS
    rc=previous.main()
    if rc!=0:
        return rc
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir",type=Path,required=True)
    args,_=parser.parse_known_args(sys.argv[1:])
    parent=args.output_dir/"audit_v326_gpu_manifest.json"
    m=json.loads(parent.read_text())
    if (m.get("status")!="PASS_GPU_SOURCE_NETWORK_INTEGRATION_ONLY"
            or not m.get("cuda_parity_evidence",{}).get("passed_cuda_module_count")):
        raise RuntimeError("V327 CUDA cannot be certified from parent manifest")
    result={
        "version":"V327_CPU_SOURCE_NETWORK_FIXES_GPU_HANDOFF",
        "status":"PASS_GPU_SOURCE_NETWORK_INTEGRATION_ONLY",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "git_source_sha":m["source_pin"],
        "dsdv_ctrl_fifo_capacity":DSDV_CTRL_CAP,
        "ack_phy_slots_per_radio":SOURCE_PHY_ACK_CAP,
        "max_source_parity_uavs":SOURCE_PHY_ACK_CAP,
        "added_v327_tests":list(ADDED_V327_TESTS),
        "cuda_parity_evidence":m["cuda_parity_evidence"],
        "parent":"audit_v326_gpu_manifest.json",
        "world_steps":m["world_steps"],
        "envs":m["envs"],
        "matd3_updates":m["matd3_updates"],
        "full_simpy_parity_proven":False,
        "random_bit_exactness_proven":False,
        "20k_training_convergence_proven":False,
    }
    p=args.output_dir/"audit_v327_gpu_manifest.json"
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("V327_GPU_NETWORK_AUDIT_PASS",p)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
