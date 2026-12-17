#!/usr/bin/env python3
"""V421 main train preset: closed obstacle contact and full FP32 boundary replay."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.v419_train_only_utd4 import build_parser,run_profile

def main(argv=None):
    parser=build_parser()
    parser.description='V421: E1024/B2048/replay1M/UTD4, closed contact, eval deferred'
    parser.set_defaults(contact_rule='v421_closed',wandb_project='uav-v421')
    return run_profile(parser.parse_args(argv))

if __name__=='__main__':raise SystemExit(main())
