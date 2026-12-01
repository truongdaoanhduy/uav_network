"""V205 strict vanilla 4-way comparison: U4 (U2 on 12GiB), FP32 Replay, paired Val50/Test1000.

A DRY PLAN, not a training job. This intentionally never enables BatchNorm.
"""
from __future__ import annotations
import argparse
import json
import shlex
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.gpu.v176_deferred_launch import parse_args,plan
from scripts.gpu.v196_cuda_compact_replay import compact_bytes

HARDWARE={
 'kaggle_2xt4':dict(envs=1024,batch=2048,updates=4,replay=524288,mode='dual',reserve=4.0,
                    learner='cuda:1',world='cuda:0',min_card_gib=16),
 'vast_24gb':dict(envs=1024,batch=2048,updates=4,replay=1024000,mode='single',reserve=5.5,
                  learner='cuda:0',world='cuda:0',min_card_gib=24),
 'vast_12gb':dict(envs=512,batch=2048,updates=2,replay=262144,mode='single',reserve=5.5,
                  learner='cuda:0',world='cuda:0',min_card_gib=12),
}

def build(*,hardware:str='kaggle_2xt4',episodes:int=11000,seed:int=44,
          destination:Path|None=None,validation_episodes:int=50):
    if hardware not in HARDWARE:raise ValueError('Unknown hardware class: '+str(hardware))
    if episodes not in (11000,20000):raise ValueError('11k pilot or 20k full only')
    if validation_episodes not in (50,100):raise ValueError('Paired Val50 or Val100 only')
    x=HARDWARE[hardware]
    stride=(2000 if episodes==20000 else 1000)*1024//x['envs']
    dest=destination or ROOT/'reports/v205_plan'/hardware
    replay_gib=compact_bytes(x['replay'],x['envs'],obs_storage_dtype='fp32')/2**30
    if replay_gib+x['reserve'] >= x['min_card_gib']:
        raise MemoryError('Configured memory estimate cannot fit safety reserve')
    report={'version':'V205_U4_FP32_PAIRED_VAL50_VANILLA','source_ref':'V204 b23863d',
            'hardware':hardware,'episodes':episodes,'seed':seed,'storage':'GPU FP32',
            'compute':'torch float32 highest no AMP no TF32','algorithm_changes':False,
            'layernorm':False,'batchnorm':False,'critic_huber':False,'grad_clip':False,
            'validation_episodes':validation_episodes,'test_episodes':1000,
            'world_gpu':x['world'],'learner_gpu_and_replay':x['learner'],
            'envs':x['envs'],'batch':x['batch'],'updates_per_vector_step':x['updates'],
            'replay_capacity':x['replay'],'replay_gib':replay_gib,
            'reserve_gib':x['reserve'],'gpu_class_min_gib':x['min_card_gib'],
            'approximate_gpu_budget_gib':replay_gib+x['reserve'],
            'replay_ratio':x['updates']*x['batch']/x['envs'],
            'updates_per_transition':x['updates']/x['envs'],
            'episode_history_equivalent':x['replay']/x['envs']/1000,
            'snapshot_stride_vector_steps':stride,'learning_starts':131072,
            'limitations':['Memory is a calculated estimate, not Kaggle or 24GiB peak GPU telemetry',
                           'Val50 is noisier than Val100; final Test1000 unchanged',
                           'U4 is a conservative experiment, not a proven safe RL threshold',
                           'All commands DRY: require manual --execute for a paid complete training run',
                           'A stop after 240 vector steps cannot prove good held-out return'],
            'runs':[]}
    for alg in ('matd3','masac'):
      for share in (False,True):
        variant='shared' if share else 'independent'
        flags=['--algorithm',alg,'--gpu-mode',x['mode'],'--v196-fast-t4-profile',
               '--v196-batched-critics','--v200-flex-baseline',
               '--v200-updates-per-step',str(x['updates']),
               '--v200-replay-capacity',str(x['replay']),
               '--v200-snapshot-stride',str(stride),
               '--v205-validation-episodes',str(validation_episodes),
               '--episodes',str(episodes),'--envs',str(x['envs']),
               '--batch-size',str(x['batch']),
               '--replay-backend','cuda_compact_fp32',
               '--fp32-matmul-precision','highest','--seed',str(seed),
               *(['--parameter-sharing'] if share else ['--v199-independent-bmm'])]
        args=parse_args(flags)
        p=plan(args,alg,dest/alg/variant,variant)
        cmd=p['training_command']
        expected={'--envs':str(x['envs']),'--batch-size':str(x['batch']),
                  '--replay-capacity':str(x['replay']),'--updates-per-step':str(x['updates']),
                  '--replay-backend':'cuda_compact_fp32','--fp32-matmul-precision':'highest',
                  '--learning-starts':'131072','--episode-steps':'1000',
                  '--lr-schedule':'constant','--deferred-actor-every-vector-steps':str(stride),
                  '--world-device':x['world'],'--learner-device':x['learner']}
        for key,val in expected.items():
            if key not in cmd or cmd[cmd.index(key)+1]!=val:
                raise RuntimeError(f'Worker argument drift {key}: expected {val}')
        val=p['post_training_command']
        if val[val.index('--validation-episodes')+1]!=str(validation_episodes):
            raise RuntimeError('Val50 not propagated to deferred evaluator')
        if val[val.index('--test-episodes')+1]!='1000':
            raise RuntimeError('Test1000 must remain unchanged')
        if ('--share-actor-parameters' in cmd)!=share:raise RuntimeError('Sharing drift')
        if ('--independent-bmm' in cmd)==share:raise RuntimeError('Independent-BMM drift')
        if any(z in cmd for z in ('--amp-fp16','--amp-bf16','--fused-adam','--v147-inactive-agent-mask')):
            raise RuntimeError('Prohibited nonvanilla variant/precision')
        report['runs'].append(dict(algorithm=alg,actor_parameters=variant,
           name=f'{alg}_{variant}',execute=False,
           launcher_dryrun_shell=shlex.join(['python','scripts/gpu/v176_deferred_launch.py',*flags]),
           worker_command_from_actual_parser=cmd,
           deferred_validation_command=val))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',choices=HARDWARE,default='kaggle_2xt4')
    p.add_argument('--episodes',type=int,choices=(11000,20000),default=11000)
    p.add_argument('--validation-episodes',type=int,choices=(50,100),default=50)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args(argv)
    out=a.output or ROOT/'reports/v205_plan'/f'{a.hardware}_{a.episodes}_val{a.validation_episodes}.json'
    result=build(hardware=a.hardware,episodes=a.episodes,seed=a.seed,
                 destination=out.parent,validation_episodes=a.validation_episodes)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('SAVED',out,'estimated_replay_GiB',round(result['replay_gib'],3),
          'RR',result['replay_ratio'],'VAL',result['validation_episodes'])
    for run in result['runs']:
        print('\n#',run['name'],'DRY RUN ONLY\n',run['launcher_dryrun_shell'])
    print('\nNo training started. Add --execute to exactly ONE launcher command.')
if __name__=='__main__':main()
