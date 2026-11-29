#!/usr/bin/env python3
"""Inspect/CPU-smoke V152 optional action profiles without touching active V151."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from uav_network.experimental.v152_action_profiles import (
    load_profile,cpu_one_step,frozen_integrity,
)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/actions/v152_choose_actions.yaml")
    parser.add_argument("--algorithm",choices=("matd3","masac"),default="matd3")
    parser.add_argument("--smoke",action="store_true",
                        help="Execute ONE real CPU env + learner act; never start billed training")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    profile=load_profile(args.config)
    frozen_integrity(ROOT)
    report={"status":"ACTION_CONFIG_VALIDATED",
      "profile":profile.label,"backend":profile.backend,
      "power_enabled":profile.tx_power.enabled,
      "relay_enabled":profile.relay.enabled,
      "continuous_actions":profile.continuous_dim,
      "discrete_options":profile.discrete_options,
      "discrete_head_learned":profile.relay.enabled,
      "relay_interpretation":"learned peer-data destination, not routing next-hop",
      "original_v103_and_canonical_sha_verified":True,
      "warp_training_ready":not(profile.tx_power.enabled or profile.relay.enabled),
      "warnings":["Power bounds 0.05-0.4W are experiment candidates, not PHY-calibrated.",
                  "Warp experimental TX/peer actions remain unsupported; no active V151 changes."]}
    if args.smoke:
        if profile.backend!="cpu":
            parser.error("--smoke with baseline backend=warp is not CPU experimental smoke")
        report["cpu_smoke"]=cpu_one_step(profile,ROOT,args.algorithm)
        report["status"]="CPU_ONE_STEP_PASS"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
