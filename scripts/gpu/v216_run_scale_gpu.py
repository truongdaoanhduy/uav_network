#!/usr/bin/env python3
"""V216 same-seed GPU action-saturation experiment for observation scale hypotheses.

Scenario, learner algorithms, replay type remain byte-identical. Applies fixed
FP32 input transformation in actor + ALL centralized critics + all replay +
snapshot & held-out eval paths. Opt-in only, never training-mode change.
"""
from __future__ import annotations
import argparse,os,hashlib,json,sys,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
from scripts.gpu.v206_actor_saturation_probe import evaluate
from scripts.gpu.v211_observation_preprocess import SUPPORTED_MODES

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
    p.add_argument('--mode',choices=('raw','semantic_minmax','semantic_centered'),required=True)
    p.add_argument('--steps',type=int,choices=(240,1000),required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert a.mode in SUPPORTED_MODES
    assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
    assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
    if a.out.exists():raise FileExistsError('refuse overwrite '+str(a.out))
    a.out.mkdir(parents=True)
    cmd,info=plan_command(algorithm=a.algorithm,mode='raw',output_dir=a.out,
                          steps=a.steps,actor_lr=.0003,policy_delay=2)
    # Changing ONLY the observer-visible policy/critic features:
    assert cmd[cmd.index('--v211-observation-transform')+1]=='raw'
    cmd[cmd.index('--v211-observation-transform')+1]=a.mode
    cmd[1]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
    for flag,value in [('--fp32-matmul-precision','highest'),('--replay-backend','cuda_compact_fp32'),
                       ('--updates-per-step','4'),('--batch-size','2048'),('--replay-action-mode','raw')]:
        assert cmd[cmd.index(flag)+1]==value,(flag,cmd)
    assert '--v213-matd3-pre-tanh-reg' not in cmd
    assert cmd[cmd.index('--lr-schedule')+1]=='constant'
    env=dict(os.environ)
    env.update(WANDB_MODE='disabled',V214_LOG_DIR=str(a.out),
               UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
               PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
    info.update(algorithm=a.algorithm,mode=a.mode,vector_steps=a.steps,launcher='v216_GPU_matched',
                algorithm_modified=False,scenario_modified=False,FP32=True,policy_delay=2 if a.algorithm=='matd3' else None)
    (a.out/'worker_command.json').write_text(json.dumps({'command':cmd,'meta':info,'environment_flags':{'UAV_V215_DISK_MODE':'0','UAV_V215_DISK_PENALTY_WEIGHT':'0'}},indent=2)+'\n')
    t0=time.monotonic()
    with (a.out/'console.log').open('w') as f:
        proc=subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    bounded=a.out/'bounded_result.json'
    if not bounded.exists():raise RuntimeError((a.out/'console.log').read_text()[-2700:])
    d=json.loads(bounded.read_text())
    assert proc.returncode==1,proc.returncode
    assert d['world_steps']==a.steps and d['overflow_checked_steps']==a.steps
    assert d['v211_observation_transform']==a.mode
    assert d['v211_transform_applied_to_actor_critic_replay']==(a.mode!='raw')
    assert d['v183_replay_backend']=='cuda_compact_fp32'
    assert d['true_transition_count']==a.steps*1024
    expected_updates=452 if a.steps==240 else 3492
    assert d['updates']==expected_updates,(d['updates'],expected_updates)
    exp_err=f"Training episode goal unmet by max vector steps: {1024 if a.steps==1000 else 0}/20000"
    assert d['error']==exp_err,(d['error'],exp_err)
    assert d['training_episodes_completed']==(1024 if a.steps==1000 else 0)
    assert (a.out/'critic_action_gradient.jsonl').is_file()
    assert (a.out/'world_shield_layers.jsonl').is_file()
    checkpoints={}
    for step in (0,200,a.steps if a.steps==1000 else 0):
        f=a.out/f'actors/actor_step{step:08d}.pt'
        assert f.is_file(),f
        checkpoints[str(step)]=evaluate(checkpoint=f,algorithm=a.algorithm)
        assert checkpoints[str(step)]['v211_observation_transform']==a.mode
        assert checkpoints[str(step)]['fp32_input'] and checkpoints[str(step)]['fp32_raw']
    gradient=[json.loads(i) for i in (a.out/'critic_action_gradient.jsonl').read_text().splitlines()]
    shield=[json.loads(i) for i in (a.out/'world_shield_layers.jsonl').read_text().splitlines()]
    out=dict(algorithm=a.algorithm,mode=a.mode,train_seed=44,envs=1024,batch=2048,UTD=4,
             actor_lr=.0003,critic_lr=.0003,policy_delay=2 if a.algorithm=='matd3' else None,
             FP32=True,replay_backend='cuda_compact_fp32',steps=a.steps,completed_episodes=d['training_episodes_completed'],
             optimizer_updates=d['updates'],training_full20k_completed=False,val100_new_completed=False,
             time_sec=time.monotonic()-t0,actor_checkpoint_probes=checkpoints,
             last_critic_action_grad={k:gradient[-1][k] for k in ('updates','mean_abs_z','saturation_099',
                                     'dq1_da_abs_mean','dQ1_dz_abs_mean','q1_outward_frac','tanh_jac_mean')},
             last_world_shield=shield[-1])
    (a.out/'V216_GPU_VERIFIED_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
    print("V216_GPU_PASS",json.dumps({k:v for k,v in out.items() if k!='actor_checkpoint_probes'}),flush=True)

if __name__=='__main__':main()
