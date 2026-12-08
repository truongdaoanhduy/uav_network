#!/usr/bin/env python3
"""ONE supported full-flow network configuration for the UAV research project.

Network: pinned UavNetSim IEEE 802.11b/CSMA-CA, analytic A2A,
         ONE channel, DSDV, queue=200, ACK/retry/TTL and GCS metrics.
Mission: 6 UAV + GCS, 15 targets, 10 buildings, 3 blackouts, DS+AoI.
Altitude 100m; target/building FoV from h*tan(45deg), peer FoV equals that radius.
Control: Zhang force XY2, Zhang Drones 2024 3D/obstacle+3D/peer Actor65,
         Eq(27/28/29-32) rewards, NO safety shield.
Learner: vanilla FP32 MATD3, no actor/critic BatchNorm, fixed GCS-only
         application traffic, GPU FP32 compact replay. Seed=44.

No Greedy / path-vector / Sionna / peer data mule / hybrid action switch.
This is a single entrypoint; old scripts are historical test dependencies,
not an alternative training path.

Run:
    python scripts/gpu/train_fullflow_v336.py --output /path/to/experiment.json
    python scripts/gpu/train_fullflow_v336.py --smoke --output /tmp/smoke.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
SRC=ROOT/'research/zhang_xue/src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))

SCENARIO=ROOT/'research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml'
LEARNER=ROOT/'configs/learners/production_matd3_v313.yaml'
RUNNER=ROOT/'scripts/gpu/run_v81_real_rollout.py'
# Immutable V336 experiment identity. Future scientific changes require
# a separate version; never silently edit the frozen scenario or learner.
SCENARIO_SHA256='a502277cb8af57649caaf6cfff4139749b5594b83e5e92906d6aabb217b351ca'
LEARNER_SHA256='d797f997abf06287e0f54d31c4d00039e6f08f7cf34a0ecd498f88016a6f70e0'


# ONE scientific choice. Operational smoke/GPUs change no physical equations.
@dataclass(frozen=True)
class FrozenProductionV336:
    algorithm: str = 'matd3'
    routing: str = 'dsdv'
    phy: str = 'uavnetsim_a2a'
    channels: int = 1
    envs: int = 1024
    horizon: int = 1000
    episodes: int = 20000
    vector_steps_cap: int = 20000
    replay_limit_requested: int = 500000
    batch: int = 2048
    updates_per_vector_step: int = 4
    learning_starts_transitions: int = 4096
    uniform_warmup_transitions: int = 4096
    compact_final_capacity: int = 65536
    seed: int = 44
    actor_obs: str = 'zhang_obstacle_peer65'
    peer_dissemination: bool = False
    data_mule_forwarding: bool = False
    e2e_window: int = 1
    checkpointing: bool = False

PROFILE=FrozenProductionV336()


def _network_fixed_flags()->tuple[str,...]:
    """Internal historical tags required by runner guards, NOT public options."""
    return (
        '--canonical-v336',
        '--v312-upstream-routing','dsdv',
        '--v311-uavnetsim-single-source',
        '--v309-uavnetsim-borrowed-core',
        '--uavnetsim-warp-a2a-v298',
        '--matd3-reference-v295',
        '--zhang-smaller-scene-v293',
        '--zhang-amax10-v292',
        '--zhang-confirm95-v291',
        '--zhang-vmax50-v290',
        '--zhang-reward-align-v288',
        '--zhang-reward-no-shield',
        '--zhang-force-action',
    )


def _cli(argv:list[str]):
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--output',type=Path,required=True,help='fresh JSON result path')
    ap.add_argument('--smoke',action='store_true',help='same full flow in 64 worlds, 5 steps for integration check')
    ap.add_argument('--world-device',default='cuda:0',help='CUDA device to simulate on')
    ap.add_argument('--learner-device',default='cuda:0',help='CUDA device for FP32 MATD3; e.g. cuda:1 on T4x2')
    ap.add_argument('--dry-run',action='store_true',help='validate source and print one resolved launch command')
    return ap.parse_args(argv)


def _compact_capacity(envs:int, requested:int)->int:
    """CUDA compact replay needs capacity divisible by env count. Never exceed 500k."""
    result=requested//envs*envs
    if result<2*envs:
        raise ValueError('Insufficient replay for two whole vector transitions')
    return result


def canonical_network_overrides()->dict:
    """One source-authoritative A2A+DSDV network config for TRAIN and EVAL."""
    from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
    return {
        **apply_v311_source_defaults(),
        'routing_profile':'dsdv',
        'e2e_window_per_destination':1,
    }


def verify_profile_source()->dict:
    """Original UavNetSim is the source of PHY/MAC constants; fail closed."""
    import hashlib
    for name,path,expected in (
        ('scenario',SCENARIO,SCENARIO_SHA256),
        ('MATD3 learner',LEARNER,LEARNER_SHA256),
    ):
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected:
            raise RuntimeError(f'V336 {name} changed: frozen sha256 mismatch')
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from scripts.gpu.v311_uavnetsim_single_source import (
        apply_v311_source_defaults,verify_v311_single_source,
    )
    from scripts.gpu.v312_uavnetsim_routing_contract import verify_v312_routing_source
    params=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=2,device='cpu',seed=PROFILE.seed,
        **canonical_network_overrides(),
        strict_braking_terminate=False,
        emit_pooled_observation=False,zhang_force_action=True,
        zhang_reward_no_shield=True,
    )
    if (params.uav_alt_m!=100.0 or abs(params.fov_radius_m-100.0)>1e-7 or
        params.pd!=0.9 or params.pf!=0.1 or
        params.v_max_mps!=40.0 or params.dt_s!=1.0 or params.uav_safe_distance_m!=50.0 or
        params.enable_peer or params.enable_data_mule or
        params.horizon!=PROFILE.horizon or params.num_targets!=15 or
        params.num_buildings!=10 or params.num_blackouts!=3 or
        params.obs_schema_v2):
        raise RuntimeError('Canonical scenario changed; peer/mule/horizon/scene/observation must be frozen')
    borrowed=verify_v311_single_source(ROOT,params)
    routing=verify_v312_routing_source(ROOT,params)
    return {
        'profile':'V336_MATD3_DSDV_A2A_ONE_FLOW',
        'single_routing':PROFILE.routing,
        'phy':PROFILE.phy,
        'source_pin':routing['source_pin'],
        'v311_source':borrowed['result'],
        'v312_routing_source':routing['status'],
        'peer_dissemination':False,
        'auto_fov':{'uav_altitude_m':float(params.uav_alt_m),
                    'target_obstacle_fov_radius_m':float(params.fov_radius_m),
                    'peer_fov_radius_m':float(params.fov_radius_m)},
        'data_mule_forwarding':False,
        'whole_uavnetsim_parity_proven':False,
    }


def validate_effective_v336(params,args)->None:
    """Guard against bypassing production profile via direct underlying runner."""
    import hashlib
    if (hashlib.sha256(SCENARIO.read_bytes()).hexdigest()!=SCENARIO_SHA256 or
        hashlib.sha256(LEARNER.read_bytes()).hexdigest()!=LEARNER_SHA256):
        raise ValueError('V336 immutable source scenario/learner hash mismatch')
    from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
    from zhang_xue.configuration.loader import load_scenario
    orig=load_scenario(SCENARIO)
    required={
        'routing_profile':'dsdv',
        'obstacle_model':'uavnetsim_a2a',
        'queue_capacity':200,
        'data_frame_profile':'uavnetsim_plus_ds_app',
        'enable_peer':False,
        'enable_data_mule':False,
        'zhang_force_action':True,
        'zhang_reward_no_shield':True,
        'strict_braking_terminate':False,
        'emit_pooled_observation':False,
        'e2e_window_per_destination':1,
        'horizon':PROFILE.horizon,
        'num_targets':15,
        'num_buildings':10,
        'num_blackouts':3,
        'obs_schema_v2':False,
        'uav_alt_m':100.0,
        'fov_radius_m':100.0,
        'pd':0.9,
        'pf':0.1,
        'v_max_mps':40.0,
        'dt_s':1.0,
        'a_max_mps2':8.0,
        'uav_safe_distance_m':50.0,
        'source_dynamic_phy_v330':False,
    }
    required.update(apply_v311_source_defaults())
    for k,expected in required.items():
        actual=getattr(params,k)
        if isinstance(expected,float):
            import math
            okay=isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=1e-12)
        else:
            okay=type(actual)==type(expected) and actual==expected
        if not okay:
            raise ValueError(f'V336 canonical world mismatch {k}: {actual!r} != {expected!r}')
    if not (args.matd3_reference_v295 and args.v311_uavnetsim_single_source
            and args.v312_upstream_routing=='dsdv' and args.algorithm=='matd3'
            and args.baseline_mode=='canonical_continuous'
            and args.actor_observation_mode==PROFILE.actor_obs
            and args.replay_action_mode=='raw' and not args.learned_communication
            and args.e2e_window==1 and not args.matd3_actor_bn
            and not args.matd3_actor_hidden_bn and not args.save_checkpoint
            and not args.resume and not args.checkpoint_interval):
        raise ValueError('V336 canonical runner configuration has been altered')
    if Path(args.scenario).resolve()!=SCENARIO.resolve() or Path(args.learner_config).resolve()!=LEARNER.resolve():
        raise ValueError('V336 canonical scenario/learner file changed')
    if any(v not in ('w_loc_team=0.0','exploration_reward_mode=ds_ignorance') for v in args.scenario_set):
        raise ValueError('V336 does not permit arbitrary mission YAML overrides')
    if args.uniform_warmup_transitions!=min(4096,args.learning_starts):
        raise ValueError('V336 uniform warmup inconsistent with learning starts')
    if params.enable_peer!=orig.enable_peer_dissemination:
        raise ValueError('V336 app peer dissemination was silently reenabled')


def build_command(argv:list[str])->list[str]:
    args=_cli(argv)
    if not SCENARIO.is_file() or not LEARNER.is_file():
        raise FileNotFoundError('Canonical scenario or MATD3 learner YAML missing')
    if not args.world_device.startswith('cuda') or not args.learner_device.startswith('cuda'):
        raise ValueError('V336 full-flow requires CUDA devices')
    # Smoke changes only operational scale. Scenario, network and algorithm are identical.
    if args.smoke:
        envs,steps,episodes,batch,learning,replay,update,warmup,log=(
            64,5,0,128,128,4096,1,128,1,
        )
    else:
        envs=PROFILE.envs
        steps=PROFILE.vector_steps_cap
        episodes=PROFILE.episodes
        batch=PROFILE.batch
        learning=PROFILE.learning_starts_transitions
        replay=_compact_capacity(envs,PROFILE.replay_limit_requested)
        update=PROFILE.updates_per_vector_step
        warmup=PROFILE.uniform_warmup_transitions
        log=100
    # No nested V2xx launcher chain. One underlying implementation, fixed profile.
    cmd=[
        sys.executable,str(RUNNER),*_network_fixed_flags(),
        '--algorithm','matd3',
        '--scenario',str(SCENARIO),
        '--learner-config',str(LEARNER),
        '--baseline-mode','canonical_continuous',
        '--replay-action-mode','raw',
        '--actor-observation-mode',PROFILE.actor_obs,
        '--replay-backend','cuda_compact_fp32',
        '--compact-final-capacity',str(PROFILE.compact_final_capacity),
        '--envs',str(envs),'--steps',str(steps),
        '--target-episodes',str(episodes),
        '--updates-per-step',str(update),
        '--batch-size',str(batch),
        '--learning-starts',str(learning),
        '--replay-capacity',str(replay),
        '--uniform-warmup-transitions',str(warmup),
        '--log-interval',str(log),
        '--seed',str(PROFILE.seed),
        '--world-device',args.world_device,
        '--learner-device',args.learner_device,
        '--allow-experimental-physics',
        '--output',str(args.output),
    ]
    if not args.smoke:
        cmd.extend(['--eval-episodes','1000','--eval-seed','10044'])
    if cmd.count('--v312-upstream-routing')!=1 or '--scenario-set' in cmd:
        raise RuntimeError('V336 canonical network command corruption')
    return cmd


def make_compact_summary(result:dict)->dict:
    """One readable result instead of scanning the historical runner's flags."""
    if not result.get('integration_pass') or not result.get('v336_single_production_flow'):
        raise ValueError('Never publish a canonical PASS summary for incomplete/foreign runs')
    m=result.get('v313_episode_network_metrics')
    if not isinstance(m,dict):
        raise ValueError('V336 per-episode network metrics missing')
    p=result.get('world_params',{})
    if p.get('routing_profile')!='dsdv' or p.get('enable_peer') or p.get('enable_data_mule'):
        raise ValueError('V336 output is not the single DSDV/GCS flow')
    return {
        'name':'V336_ONE_FLOW_UAVNETSIM_A2A_DSDV_MATD3',
        'integration_pass':True,
        'algorithm':result['algorithm'],
        'routing':'dsdv',
        'radio_phy':'uavnetsim_a2a',
        'mac':'802.11b_CSMA_CA',
        'channel_count':1,
        'queue_capacity':p['queue_capacity'],
        'peer_app_dissemination':False,
        'data_mule_app':False,
        'envs':result['envs'],
        'vector_steps':result['world_steps'],
        'completed_episodes':result['episodes_ended_total'],
        'matd3_updates':result['updates'],
        'replay_backend':result['replay_backend'],
        'actor_observation_mode':result['actor_observation_mode'],
        'source_commit':result['v312_upstream_routing_contract']['source_pin'],
        'source_verified':(
            result['v311_upstream_single_source_contract']['result']=='PASS_SOURCE_BOUND'
            and result['v312_upstream_routing_contract']['status']=='V312_PINNED_ROUTING_SOURCE_PASS'
        ),
        'network_episode_metrics':m,
        'scientific_status':result['scientific_status'],
        'heldout':{
            'requested_worlds':result['heldout_evaluation']['eval_episodes_requested'],
            'completed_worlds':result['heldout_evaluation']['completed_episodes'],
            'network_mode':result['heldout_evaluation']['network_profile'],
            'eval_seed':result['heldout_evaluation']['eval_seed'],
        } if result.get('heldout_evaluation') else None,
        'safety_gate_pass':result.get('safety_gate_pass'),
        'caveat':'Short smoke or partial episodes do not imply successful 20k-episode training or mature PDR.',
    }


def main(argv:list[str]|None=None)->int:
    args=list(sys.argv[1:] if argv is None else argv)
    try:
        parsed=_cli(args)
        cmd=build_command(args)
        source=verify_profile_source()
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        print('V336 source/flow guard failed: '+str(exc),file=sys.stderr)
        return 2
    if parsed.dry_run:
        print(json.dumps(source,indent=2))
        print(shlex.join(cmd))
        return 0
    # Native runner writes immutable full provenance. After a real successful
    # run, emit one small human-readable summary for the canonical workflow.
    proc=subprocess.run(cmd,cwd=ROOT,check=False)
    if proc.returncode:
        return proc.returncode
    with parsed.output.open(encoding='utf-8') as f:
        result=json.load(f)
    summary=make_compact_summary(result)
    out=parsed.output.with_suffix('.summary.json')
    # Fail rather than overwrite someone else's summary.
    with out.open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print('V336_SINGLE_FLOW_SUMMARY='+str(out))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
