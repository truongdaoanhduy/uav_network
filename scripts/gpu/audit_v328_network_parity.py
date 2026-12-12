#!/usr/bin/env python3
"""V328 CPU-only original UavNetSim versus V327 Warp mismatch audit.

A PASS here means the named *divergence exists*, NOT that the two systems
match. These scenarios are intentionally pinned to V327 and should be
removed/reversed when their discrepancies are fixed in later versions.
No original source or production kernel mutation occurs.

Pinned original: c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
CASES=Path(__file__).resolve().parent/"audit_v328_cases"
PIN="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
BASE_V327="561748bc162fd361386643c389b1c2d0e8875d51"
CASE_META={
"mixed_fifo_priority":("DATA-before-HELLO but Warp prioritizes HELLO","high_network_parity"),
"late_receive_expiry":("Late PHY-success DATA credited in source, rejected in Warp","high_network_parity_conditional"),
"exact_expiry_send":("Source feed_packet rejects exact-expiry DATA, Warp admits","medium_network_parity_rare_boundary"),
"duplicate_ring16":("Source global unique packet IDs vs Warp 16 recent seq ring","medium_conditional_burst"),
"dsdv_max_metric":("Source DSDV accepts 7 hops; Warp 6-hop guard rejects","medium_mission_policy"),
"a2a_snapshot":("Source 100ms/1m A2A snapshots vs mission 1s static RF window","high_scientific_model_validity"),
"pdr_offer_action_gate":("Source count generated DATA even without route; Warp action gate offers zero","high_PDR_metric_definition"),
}
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    orig=subprocess.check_output(["git","-C",str(ROOT/"third_party/UavNetSim"),"rev-parse","HEAD"],text=True).strip()
    if orig!=PIN:raise RuntimeError(f"Unexpected UavNetSim source SHA {orig}")
    upstream=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    if upstream!=BASE_V327 and subprocess.run(["git","-C",str(ROOT),"merge-base","--is-ancestor",BASE_V327,upstream]).returncode!=0:
        raise RuntimeError(f"V327 commit not ancestor of {upstream}")
    passed=[]
    for key,(explain,impact) in CASE_META.items():
        f=CASES/f"{key}.py"
        if not f.is_file():raise FileNotFoundError(f)
        r=subprocess.run([sys.executable,str(f)],cwd=ROOT,text=True,
            capture_output=True,timeout=45)
        entry={"case":key,"severity":impact,"explanation":explain,
               "script":str(f.relative_to(ROOT)),"exit_code":r.returncode,
               "stdout_tail":"\n".join(r.stdout.splitlines()[-9:]),
               "stderr_tail":"\n".join(r.stderr.splitlines()[-5:]),
               "script_sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
        passed.append(entry)
        print("COUNTEREXAMPLE",key,"CONFIRMED" if r.returncode==0 else "FAILED_TO_REPRODUCE")
    manifest={
        "audit":"V328_PINNED_ORIGINAL_VS_WARP_V327_NETWORK",
        "interpretation":"PASS confirms source-V327 DIFFERENCE, NOT agreement",
        "source_pin":PIN,"production_base_V327":BASE_V327,
        "audit_commit":upstream,
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "execution":"CPU_ONLY",
        "cases":passed,
        "n_counterexamples_confirmed":sum(x["exit_code"]==0 for x in passed),
        "n_cases":len(passed),
        "no_production_changes_by_audit":True,
        "whole_simpy_warp_parity_proven":False,
        "gpu_cuda_parity_proven":False,
        "20k_episode_training_proven":False,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    print("SOURCE_V328_COUNTEREXAMPLE_AUDIT",manifest["n_counterexamples_confirmed"],"/",manifest["n_cases"],"OUTPUT",args.output)
    return 0 if manifest["n_counterexamples_confirmed"]==manifest["n_cases"] else 1

if __name__=="__main__":
    raise SystemExit(main())
