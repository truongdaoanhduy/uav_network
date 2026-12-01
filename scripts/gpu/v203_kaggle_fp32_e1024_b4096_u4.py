"""Verified V203 Kaggle 2×T4 *dry-plan* (never starts GPU training).

E1024 B4096 U4 R524288 full FP32, canonical V157, seed44.
Use --episodes 11000 or 20000. Outputs four baseline variants.
"""
from __future__ import annotations
import argparse,json,sys,shlex
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v176_deferred_launch import parse_args,plan
from scripts.gpu.v196_cuda_compact_replay import compact_bytes

R_DEFAULT=524288
E=1024
B=4096
U=4
LEARNING_STARTS=131072
MEMORY_RESERVE_GIB=4.0

def build(episodes: int, destination: Path, *, replay_capacity: int = R_DEFAULT):
    if episodes not in (11000,20000):raise ValueError('Only 11000 or 20000 episodes')
    if replay_capacity not in (524288,655360):raise ValueError('Kaggle T4 FP32 only allows R524288 or optional R655360; R1M is too large on one T4')
    stride=1000 if episodes==11000 else 2000
    bytes_replay=compact_bytes(replay_capacity,E,obs_storage_dtype='fp32')
    result={
       'version':'V203_KAGGLE_DUAL_T4_STRICT_FP32',
       'episodes':episodes,'seed':44,'envs':E,'batch_size':B,
       'updates_per_vector_step':U,'replay_capacity':replay_capacity,
       'learning_starts_transitions':LEARNING_STARTS,
       'replay_storage':'cuda:1','world_device':'cuda:0','learner_device':'cuda:1',
       'storage_dtype':'FP32','compute_precision':'highest_FP32_no_AMP_no_TF32',
       'replay_GiB':bytes_replay/2**30,
       'safety_reserve_GiB':MEMORY_RESERVE_GIB,
       'replay_horizon_equivalent':replay_capacity/E/1000,
       'samples_per_collected_transition':B*U/E,
       'optimizer_updates_per_collected_transition':U/E,
       'fixed_scenario':'V157 6 UAV × 15 targets × H1000 × 2 XY actions',
       'validation_actor_stride':stride,
       'runs':[],
       'limitations':['DRY PLAN only; no Kaggle 2×T4 full-run GPU memory profile',
                      'Higher replay capacity has no guaranteed reward improvement',
                      'FP32 1M replay does not meet current 4GiB T4 safety reserve',
                      '4 sequential runs; do not run them simultaneously on one 2×T4 session'],
    }
    for algo in ('matd3','masac'):
        for shared in (False,True):
            variant='shared' if shared else 'independent'
            options=['--algorithm',algo,'--gpu-mode','dual','--v196-fast-t4-profile',
                     '--v196-batched-critics','--v200-flex-baseline',
                     '--v200-replay-capacity',str(replay_capacity),'--v200-updates-per-step',str(U),
                     '--v200-snapshot-stride',str(stride),'--episodes',str(episodes),
                     '--envs',str(E),'--batch-size',str(B),
                     '--replay-backend','cuda_compact_fp32',
                     '--fp32-matmul-precision','highest','--seed','44',
                     *(['--parameter-sharing'] if shared else ['--v199-independent-bmm'])]
            args=parse_args(options)
            program=plan(args,algo,destination/algo/variant,variant)
            cmd=program['training_command']
            expected={'--envs':str(E),'--batch-size':str(B),
                      '--updates-per-step':str(U),'--replay-capacity':str(replay_capacity),
                      '--replay-backend':'cuda_compact_fp32',
                      '--fp32-matmul-precision':'highest',
                      '--world-device':'cuda:0','--learner-device':'cuda:1',
                      '--learning-starts':str(LEARNING_STARTS),
                      '--deferred-actor-every-vector-steps':str(stride),
                      '--lr-schedule':'constant','--seed':'44',
                      '--episode-steps':'1000'}
            for key,want in expected.items():
                if key not in cmd or cmd[cmd.index(key)+1]!=want:
                    raise RuntimeError(f'Unexpected training configuration {key}: expected {want}')
            prohibited=['--amp-fp16','--amp-bf16','--fused-adam','--v147-inactive-agent-mask','--v149-per-agent-alpha']
            if any(x in cmd for x in prohibited):raise RuntimeError('Non-vanilla extra method or reduced precision')
            assert ('--share-actor-parameters' in cmd)==shared
            assert ('--independent-bmm' in cmd)==(not shared)
            result['runs'].append({'label':f'{algo}_{variant}',
                                   'execute':False,
                                   'launcher_cmd':['python','scripts/gpu/v176_deferred_launch.py',*options],
                                   'launcher_dryrun_shell':shlex.join(['python','scripts/gpu/v176_deferred_launch.py',*options]),
                                   'worker_command_from_actual_parser':cmd})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,choices=(11000,20000),default=11000)
    p.add_argument('--replay-capacity',type=int,choices=(524288,655360),default=524288)
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    out=args.output or ROOT/'reports/v203_config/kaggle_dualt4_fp32_e1024_b4096_u4_4way.json'
    result=build(args.episodes,out.parent,replay_capacity=args.replay_capacity)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('SAVED',out,'Replay GiB',round(result['replay_GiB'],3))
    for row in result['runs']:
        print('\n#',row['label'],'[DRY-RUN]\n'+row['launcher_dryrun_shell'])
    print('\nNo training was started. Add --execute to exactly one launcher command to run it.')

if __name__=='__main__':main()
