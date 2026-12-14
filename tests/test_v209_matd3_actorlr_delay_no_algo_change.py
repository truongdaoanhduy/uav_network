"""V209 optimizer hyperparameter ablation keeps frozen original MATD3 algorithm intact."""
from pathlib import Path
import hashlib,pytest
from scripts.gpu.v209_vanilla_lr_delay_probe import CASES,plan_command
from scripts.gpu.v208_run_job import check_source
ROOT=Path(__file__).resolve().parents[1]



def test_v209_paired_val100_seed_and_no_test1000_leakage():
 p=(ROOT/'scripts/gpu/v209_paired_val100_one.py').read_text()
 assert "if args.seed!=144044:" in p
 assert 'evaluate_one(args.checkpoint,args.algorithm,seed=args.seed,episodes=100)' in p
 assert 'test_episodes' not in p




def test_v209_cli_opt_in_fail_closed():
 s=(ROOT/'scripts/gpu/v155_cli/v151.py').read_text()
 assert 'args.algorithm != "matd3"' in s
 assert 'args.resume is not None' in s
 assert 'args.lr_schedule != "constant"' in s
 assert 'not args.fast_t4_profile' in s
 assert 'not args.v200_flex_baseline' in s
 assert 'type=float,choices=(0.0003,0.0001,0.00005)' in s
 assert 'type=int,choices=(2,4)' in s
