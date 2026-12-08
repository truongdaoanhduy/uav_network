"""V328 CPU audit invariant: SEVEN reproducible source-versus-Warp differences.

PASS here means all seven *differences* still exist in V327 production.
This is NOT a strict UavNetSim parity test; future remediation should invert
the individual case expectations and remove these case assertions.
"""
from pathlib import Path
import json
import os
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[1]
PIN="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
CASES={
    "mixed_fifo_priority","late_receive_expiry","exact_expiry_send",
    "duplicate_ring16","dsdv_max_metric","a2a_snapshot","pdr_offer_action_gate",
}


def test_audit_differential_counterexamples_are_real_and_logged(tmp_path):
    outfile=tmp_path/"V328_COUNTEREXAMPLES.json"
    env=os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"]="1"
    env["PYTHONPATH"]=str(ROOT)+os.pathsep+str(ROOT/"research/zhang_xue/src")
    result=subprocess.run(
        [sys.executable,str(ROOT/"scripts/gpu/audit_v328_network_parity.py"),
         "--output",str(outfile)],
        cwd=ROOT,env=env,text=True,capture_output=True,timeout=90,
    )
    assert result.returncode==0,(result.stdout[-2200:],result.stderr[-2200:])
    report=json.loads(outfile.read_text())
    assert report["source_pin"]==PIN
    assert report["n_counterexamples_confirmed"]==7
    assert report["n_cases"]==len(CASES)
    assert {row["case"] for row in report["cases"]}==CASES
    assert all(row["exit_code"]==0 for row in report["cases"])
    assert report["whole_simpy_warp_parity_proven"] is False
    assert report["gpu_cuda_parity_proven"] is False
    assert report["no_production_changes_by_audit"] is True
