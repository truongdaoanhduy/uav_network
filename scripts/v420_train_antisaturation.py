#!/usr/bin/env python3
"""Approved MATD3 loss experiment: pre-tanh regularization 1e-3 on V420 world."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.v419_train_only_utd4 import build_parser,run_profile


def main(argv=None):
    parser=build_parser()
    parser.description=__doc__
    parser.set_defaults(pre_tanh_reg=.001,algo='matd3',
                        checkpoint_dir=ROOT/'outputs/v420_antisaturation/matd3_seed44')
    args=parser.parse_args(argv)
    if args.algo!='matd3':parser.error('This approved experiment is MATD3-only')
    return run_profile(args)


if __name__=='__main__':raise SystemExit(main())
