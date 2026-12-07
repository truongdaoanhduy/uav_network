#!/usr/bin/env python3
"""V324 final CUDA handoff: original UavNetSim PHY/MAC parity then MATD3.

Run on an already-provisioned GPU only. Never rents/starts a cloud instance.
Does NOT infer 20,000-episode convergence from a 1,000-vector-step validation.
Original upstream source (submodule) must be pinned and unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
PIN="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
PARITY=(
    "tests/test_v323_original_channel_cca_sinr.py",
    "tests/test_v323_packet_channel_lifecycle.py",
    "tests/test_v323_multiple_source_phy_ack_frames.py",
    "tests/test_v323_gcs_rf_antenna_source.py",
    "tests/test_v324_source_phy_ack_capacity.py",
    "tests/test_v324_randomized_source_channel_cca.py",
    "tests/test_v324_randomized_source_multi_ack_sinr.py",
    "tests/test_v324_source_frozen_backoff_50seeds.py",
    "tests/test_v316_original_multiflow_source_parity.py",
)


def _run(command: list[str], outfile: Path) -> None:
    env={**os.environ,"PYTHONPATH":f"{ROOT}:{ROOT/'research/zhang_xue/src'}",
         "PYTHONDONTWRITEBYTECODE":"1"}
    with outfile.open("w") as f:
        proc=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
    if proc.returncode:
        last=outfile.read_text(errors="replace").splitlines()[-45:]
        raise RuntimeError(f"Command exit {proc.returncode}; log {outfile}\n"+("\n".join(last)))


def assert_cuda_parity_executed(log: str, test_paths: tuple[str, ...]) -> dict:
    """Require explicit CUDA PASS per parametrized test module, not CPU-only PASS.

    Pytest ``-vv`` prints concrete test item ids, e.g.
    tests/test_x.py::test_case[True-cuda:0] PASSED [ 50%].
    A CPU-only run (which previously produced 'N passed, M skipped') MUST fail.
    This is a guard against an accidental untested GPU release manifest.
    """
    observed = {}
    for relpath in test_paths:
        source = (ROOT / relpath).read_text(encoding="utf-8")
        if "cuda:0" not in source:
            continue  # source-contract-only CPU tests are still required by pytest
        item_re = re.compile(r"^" + re.escape(relpath) +
                             r"::[^\n]*\[[^]\n]*cuda:0[^]\n]*\]\s+(PASSED|SKIPPED|FAILED|ERROR)\b",
                             re.MULTILINE)
        states = item_re.findall(log)
        if not states or "PASSED" not in states or any(s != "PASSED" for s in states):
            raise RuntimeError(
                f"CUDA_PARITY_NOT_PROVEN in {relpath}: cuda states={states!r}; "
                "GPU test items must be executed and PASS, not skipped"
            )
        observed[relpath] = len(states)
    if not observed:
        raise RuntimeError("CUDA_PARITY_NOT_PROVEN: no concrete CUDA test item in source log")
    return {"passed_cuda_module_count": len(observed), "cuda_items_per_module": observed}


def preflight() -> dict:
    import torch
    import warp as wp
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        raise RuntimeError("NO_GPU: PyTorch+Warp CUDA both required. Reconnect an existing GPU; do not rent automatically.")
    pin=subprocess.check_output(["git","-C",str(ROOT/"third_party/UavNetSim"),"rev-parse","HEAD"],text=True).strip()
    if pin!=PIN:
        raise RuntimeError(f"Upstream UavNetSim source pin mismatch {pin} != {PIN}")
    return {"upstream_pin":pin,"pytorch":torch.__version__,"warp":wp.__version__,
            "available_cuda_devices":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--world-device",default="cuda:0")
    parser.add_argument("--learner-device",default="cuda:0")
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--smoke",action="store_true",
                        help="64 worlds x5 steps only; never report 1024env from this mode")
    parser.add_argument("--gcs-antenna-height-m",type=float,default=1.5)
    a=parser.parse_args()
    if a.steps<1 or a.steps>20000:parser.error("steps must be in 1..20000")
    info=preflight()
    for text in (a.world_device,a.learner_device):
        if not text.startswith("cuda:") or not text[5:].isdecimal():
            parser.error(f"Invalid CUDA device {text!r}")
        if int(text[5:])>=len(info["available_cuda_devices"]):
            parser.error(f"CUDA device not available: {text}")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        parser.error("output directory must be absent/empty; never overwrite another experiment")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    manifest={
        "status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"GPU source parity + V323 network 1/6/11 + GCS A2A 1.5m + MATD3",
        "no_checkpoint":True,
        "source_rng_python_mt_bit_exact":False,
        "full_simpy_equivalence_proven":False,
        "convergence_20k_episodes_proven":False,
        "world_device":a.world_device,"learner_device":a.learner_device,
        **info,
    }
    report=a.output_dir/"audit_v324_gpu_manifest.json"
    report.write_text(json.dumps(manifest,indent=2)+"\n")
    try:
        _run([sys.executable,str(ROOT/"scripts/gpu/generate_v311_uavnetsim_source.py"),"--check"],
             a.output_dir/"source_pin_check.log")
        _run([sys.executable,str(ROOT/"scripts/gpu/audit_v314_uavnetsim_conformance.py"),
              "--output",str(a.output_dir/"original_uavnetsim_numeric30.json")],
             a.output_dir/"source_numeric.log")
        _run([sys.executable,"-m","pytest","-vv",*PARITY,"--tb=short","--disable-warnings"],
             a.output_dir/"source_warp_cpu_cuda_parity.log")
        source_log=(a.output_dir/"source_warp_cpu_cuda_parity.log").read_text()
        # V326: A CPU-only pytest summary used to pass this check despite
        # *every CUDA test being skipped*. A GPU handoff is never validated
        # unless each selected CUDA-parametrized source module passes.
        cuda_evidence=assert_cuda_parity_executed(source_log, PARITY)
        manifest["cuda_parity_evidence"]=cuda_evidence
        report.write_text(json.dumps(manifest,indent=2)+"\n")
        result=a.output_dir/"v324_gpu_fullflow.json"
        cmd=[sys.executable,str(ROOT/"scripts/gpu/train_fullflow_v323.py"),
             "--output",str(result),"--world-device",a.world_device,
             "--learner-device",a.learner_device,"--gcs-antenna-height-m",
             str(a.gcs_antenna_height_m)]
        if a.smoke:
            cmd.append("--smoke")
        else:
            cmd.extend(["--steps",str(a.steps)])
        _run(cmd,a.output_dir/"v324_gpu_fullflow.log")
        run=json.loads(result.read_text())
        expected_steps=5 if a.smoke else a.steps
        expected_envs=64 if a.smoke else 1024
        if (run.get("status")!="V84_ROLLOUT_COMPLETED"
                or not run.get("integration_pass")
                or run.get("source_multichannel_1_6_11") is not True
                or int(run.get("overflow_checked_steps",-1))!=expected_steps
                or int(run.get("world_steps",-1))!=expected_steps
                or int(run.get("envs",-1))!=expected_envs
                or int(run.get("replay_rows_inserted",-1))!=expected_steps*expected_envs
                or int(run.get("updates",0))<=0):
            raise RuntimeError("CUDA integration violated V324 postconditions")
        manifest.update({
            "status":"PASS_GPU_SOURCE_NETWORK_INTEGRATION_ONLY",
            "world_steps":expected_steps,
            "envs":expected_envs,
            "true_transitions":run["replay_rows_inserted"],
            "matd3_updates":run["updates"],
            "overflow_checked_steps":run["overflow_checked_steps"],
            "cuda_peak_memory_bytes":run.get("cuda_peak_memory_bytes"),
            "completed_episodes":run.get("episodes_ended_total"),
            "finished_utc":datetime.now(timezone.utc).isoformat(),
            "convergence_20k_episodes_proven":False,
        })
        report.write_text(json.dumps(manifest,indent=2)+"\n")
        print("V324_GPU_SOURCE_NETWORK_INTEGRATION_PASS",report)
        return 0
    except Exception as exc:
        manifest.update({"status":"FAIL_GPU_SOURCE_NETWORK_INTEGRATION",
                         "error":str(exc),
                         "finished_utc":datetime.now(timezone.utc).isoformat()})
        report.write_text(json.dumps(manifest,indent=2)+"\n")
        raise


if __name__=="__main__":
    raise SystemExit(main())
