#!/usr/bin/env python3
"""V326 GPU handoff: inherited V324 CUDA suite + source/extension boundaries.

On CPU-only Sandbox this script fails before any output directory creation,
does not start/rent cloud GPUs, and never claims 20K episodes convergence.
When a GPU is supplied, V324's real full-flow GPU runner executes the same
pinned-SimPy↔Warp tests plus the three V325 source/blackout/ACK tests.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.gpu import audit_v324_gpu_final as previous
from scripts.gpu.audit_v325_source_network_components import audit as audit_source_components

EXTRA_TESTS=(
    "tests/test_v325_source_network_components.py",
    "tests/test_v325_blackout_building_gcs.py",
    "tests/test_v325_ds_e2e_ack_blackout.py",
    "tests/test_v326_e2e_ack_custody_stats.py",
    "tests/test_v326_network_source_layout_accounting.py",
    "tests/test_v326_pending_mask_semantics.py",
)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--world-device",default="cuda:0")
    parser.add_argument("--learner-device",default="cuda:0")
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--gcs-antenna-height-m",type=float,default=1.5)
    args=parser.parse_args()
    # Preflight does NOT start/rent a GPU and aborts before writing any output.
    hardware=previous.preflight()
    policy=audit_source_components()
    if policy["source_code_contract_status"]!="PASS":
        raise RuntimeError("V325 component audit failed before GPU tests")
    if any(test in previous.PARITY for test in EXTRA_TESTS):
        raise RuntimeError("Repeated V325 test list")
    previous.PARITY=tuple(previous.PARITY)+EXTRA_TESTS
    # Reuse V324's single source packet code and GPU full flow, rather than
    # introduce an untested alternate CUDA runner or changing the science.
    code=previous.main()
    if code!=0:
        return code
    output_dir=args.output_dir
    policy_path=output_dir/"v326_effective_source_networking_components.json"
    policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2)+"\n")
    prior=json.loads((output_dir/"audit_v324_gpu_manifest.json").read_text())
    if not prior.get("cuda_parity_evidence", {}).get("passed_cuda_module_count"):
        raise RuntimeError("V326 missing concrete CUDA tests evidence")
    if prior.get("status")!="PASS_GPU_SOURCE_NETWORK_INTEGRATION_ONLY":
        raise RuntimeError("V324 parent did not produce exact selected GPU PASS")
    manifest={
        "version":"V326_CPU_FIXED_SOURCE_NETWORK_GPU_HANDOFF",
        "status":"PASS_GPU_SOURCE_NETWORK_INTEGRATION_ONLY",
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "source_pin":hardware["upstream_pin"],
        "components_audited":len(policy["source_policy"]),
        "extra_v325_cpu_cuda_tests":list(EXTRA_TESTS),
        "world_steps":prior["world_steps"],
        "envs":prior["envs"],
        "matd3_updates":prior["matd3_updates"],
        "overflow_checked_steps":prior["overflow_checked_steps"],
        "gpu_manifest_parent":"audit_v324_gpu_manifest.json",
        "cuda_parity_evidence": prior.get("cuda_parity_evidence"),
        "simpy_universal_equivalence_proven":False,
        "20k_episodes_convergence_proven":False,
    }
    path=output_dir/"audit_v326_gpu_manifest.json"
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print("V326_GPU_SOURCE_CROSS_LAYER_VALIDATION_PASS",path)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
