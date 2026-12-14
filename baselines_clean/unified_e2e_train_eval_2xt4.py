#!/usr/bin/env python3
"""Canonical MATD3/MASAC CLI and import compatibility surface."""
from pathlib import Path
import sys
_root = str(Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_synthetic_v414 import SyntheticNeighbor82Env
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
from baselines_clean.unified_e2e_agents_v414 import *
from baselines_clean.unified_e2e_checkpoint_v414 import *
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized, _make_env, _async_eval_worker
from baselines_clean.unified_e2e_training_v414 import RunSummary, _fmt_eval_optional_v405, run_training_process
from baselines_clean.unified_e2e_cli_v414 import launch_dual_seed_mode, build_parser, main

if __name__ == '__main__':
    raise SystemExit(main())
