"""Selected V423 architecture; CPU diagnostics are explicit and production sizes stay declared."""
from dataclasses import dataclass,asdict,replace
import argparse,json,subprocess,sys
from pathlib import Path
from scripts.presets.selected_v421 import SelectedBaseline

ROOT=Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SelectedBaselineV423(SelectedBaseline):
    schema: str="V423_SELECTED_BASELINE_1"
    hidden_norm: str="batchnorm"
    network_rule: str="v422_no_route"


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train","compare","evaluate"))
    p.add_argument("--algo",choices=("matd3","masac"))
    p.add_argument("--config",type=Path,default=ROOT/"configs/baselines/selected_v423.yaml")
    p.add_argument("--cpu-config",type=Path,default=ROOT/"configs/diagnostics/v423_cpu_comparison.yaml")
    p.add_argument("--device",default="cpu")
    p.add_argument("--cpu-diagnostic",action="store_true")
    p.add_argument("--outer-steps",type=int)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(argv)
    from scripts.experiments.v423_cpu_compare import CPUConfig
    try:
        baseline=SelectedBaselineV423.load(args.config)
        budget=CPUConfig.load(args.cpu_config)
        if args.outer_steps is not None:budget=replace(budget,outer_steps=args.outer_steps)
        if args.device!="cpu":
            raise ValueError("V423 currently exposes CPU diagnostics; GPU pool4000 integration is not implemented here")
        if args.phase=="evaluate":
            raise ValueError("CPU diagnostics include their own validation; production Val100/Test1000 remains a separate GPU integration")
        if args.phase=="train" and (args.algo is None or args.outer_steps is None):
            raise ValueError("Train requires --algo and explicit --outer-steps")
        if args.phase=="compare" and args.algo is not None:
            raise ValueError("Compare runs both algorithms; do not select one")
        out=args.checkpoint_dir if args.phase=="train" else args.output_dir
        if out is None:raise ValueError("Supply --checkpoint-dir for train or --output-dir for compare")
        if not args.cpu_diagnostic and not args.dry_run:
            raise ValueError("Pass --cpu-diagnostic to acknowledge the explicit reduced CPU budget")
        cmd=[sys.executable,str(ROOT/"scripts/experiments/v423_cpu_compare.py"),
             "--config",str(args.cpu_config.resolve()),"--output",str(out.expanduser().resolve())]
        if args.outer_steps is not None:cmd+=["--outer-steps",str(args.outer_steps)]
        if args.phase=="train":
            cmd+=["--algo",args.algo,"--norm","batchnorm","--network","v422"]
        if args.dry_run:
            print(json.dumps(dict(status="PLAN_ONLY",baseline=asdict(baseline),cpu_budget=asdict(budget),
                                 reduced_cpu_diagnostic=True,production_eval4000_performed=False,
                                 test1000_performed=False,command=cmd),indent=2))
            return 0
    except (ValueError,OSError) as error:p.error(str(error))
    from scripts.maintenance.verify_scenario_lock_v423 import check
    errors=check(ROOT)
    if errors:p.error("V423 runtime lock failed: "+repr(errors))
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode
