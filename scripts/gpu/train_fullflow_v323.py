#!/usr/bin/env python3
"""V323 source-UavNetSim packet 1/6/11 + separated RF GCS antenna candidate.

Uses exactly the V313 scenario and MATD3 settings, but carries a DIFFERENT
experiment identity. Never label this candidate as immutable V313.
"""
from __future__ import annotations
import argparse,subprocess,sys,shlex,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.gpu.train_fullflow import build_command,verify_profile_source
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true',help='64env x 5step MATD3 integration smoke')
    ap.add_argument('--full-training',action='store_true',help='Require full 20,000 completed episodes; otherwise steps is an integration rollout, NOT training-completion criterion')
    ap.add_argument('--steps',type=int,default=1000,help='maximum vector steps for 1024-env candidate, NOT full20k converged training')
    ap.add_argument('--gcs-antenna-height-m',type=float,default=1.5)
    ap.add_argument('--world-device',default='cuda:0')
    ap.add_argument('--learner-device',default='cuda:0')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if not 0.<=args.gcs_antenna_height_m<=30. or args.steps<1 or args.steps>20000:
        ap.error('Invalid antenna height or vector step count')
    opts=['--output',str(args.output),'--world-device',args.world_device,'--learner-device',args.learner_device]
    if args.smoke and args.full_training: ap.error('smoke and full-training are mutually exclusive')
    if args.smoke:opts+=['--smoke']
    command=build_command(opts)
    at=command.index('--canonical-v313')
    command[at]='--v323-network-candidate'
    command += ['--v323-source-multichannel','--v323-gcs-rf-antenna-height-m',str(args.gcs_antenna_height_m)]
    if not args.smoke:
        i=command.index('--steps');command[i+1]=str(args.steps)
        if not args.full_training:
            # A fixed 1024xN integration test must not be falsely reported
            # as failed training merely because the 20K episode goal was not requested.
            i=command.index('--target-episodes');command[i+1]='0'
    provenance=verify_profile_source()
    if args.dry_run:
        print(json.dumps({'candidate':'V323_SOURCE_CHANNEL_GCS','parent':provenance,'source_channels':[1,6,11],
                'gcs_antenna_height_m':args.gcs_antenna_height_m,
                'source_rng_mt19937_bit_exact':False,'source_multi_PHY_ACK_unbounded_equiv':False,
                'full_training_20000_episode_goal':bool(args.full_training)},indent=2))
        print(shlex.join(command))
        return 0
    result=subprocess.run(command,cwd=ROOT,check=False)
    if result.returncode:return result.returncode
    data=json.loads(args.output.read_text())
    if data.get('v323_uavnetsim_source_multichannel') is not True:
        raise AssertionError('V323 source channel provenance missing from runner output')
    if data.get('v313_single_production_flow'):
        raise AssertionError('Modified V323 incorrectly labelled canonical V313')
    print('V323_CANDIDATE_COMPLETED','status',data.get('status'),'steps',data.get('world_steps'),
         'source_channels',data.get('v323_upstream_channel_source_choices'),'gcs_ant',args.gcs_antenna_height_m)
    return 0
if __name__=='__main__':raise SystemExit(main())
