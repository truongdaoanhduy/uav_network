#!/usr/bin/env python3
"""V152 config-driven dispatcher. Baseline forwards to V151, experimental actions CPU-pilot only."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from uav_network.experimental.v152_action_profiles import load_profile,frozen_integrity,cpu_one_step
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/actions/v152_choose_actions.yaml")
    parser.add_argument("--algorithm",choices=("matd3","masac","both"),default="both")
    parser.add_argument("--smoke",action="store_true",help="Only one real CPU world step in experimental mode")
    parser.add_argument("--execute",action="store_true",help="Start full V151 training only when TX/Relay are both OFF")
    parser.add_argument("--offline-ok",action="store_true")
    args=parser.parse_args()
    cfg=load_profile(args.config)
    frozen_integrity(ROOT)
    report={
      "version":"V152",
      "config":str(args.config.resolve()),
      "backend":cfg.backend,
      "profile":cfg.label,
      "tx_power_enabled":cfg.tx_power.enabled,
      "relay_enabled":cfg.relay.enabled,
      "continuous_dim":cfg.continuous_dim,
      "destination_categories":cfg.discrete_options,
      "seed":cfg.seed,
      "frozen_canonical_unchanged":True
    }
    if cfg.backend=="warp":
        if args.smoke:
            parser.error("Use V151 GPU smoke script for warp baseline; --smoke here is CPU only")
        cmd=[sys.executable,str(ROOT/"scripts/gpu/v151_launch.py"),"--algorithm",args.algorithm]
        if args.offline_ok:cmd.append("--offline-ok")
        if args.execute:cmd.append("--execute")
        report["launch_command"]=cmd
        report["status"]="EXECUTING_BASELINE_V151" if args.execute else "BASELINE_PLAN_ONLY"
        print(json.dumps(report,indent=2),flush=True)
        if args.execute:return subprocess.call(cmd,cwd=str(ROOT))
        return 0
    if args.execute:
        parser.error(
          "CPU expanded features have learner/update and one-step PHY tests, but no "
          "validated 20k-episode checkpoint/W&B runner. Refusing false training readiness.")
    if args.smoke:
        methods=("matd3","masac") if args.algorithm=="both" else (args.algorithm,)
        report["cpu_smoke"]=[cpu_one_step(cfg,ROOT,a) for a in methods]
        report["status"]="CPU_INTEGRATION_SMOKE_PASS"
    else:
        report["status"]="EXPERIMENTAL_CPU_PLAN_ONLY"
    report["not_supported_yet"]="Warp per-UAV TX PHY and learned packet next-hop routing"
    print(json.dumps(report,indent=2),flush=True)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
