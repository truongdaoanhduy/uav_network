#!/usr/bin/env python3
"""V135 fail-closed future *canonical* DS-only, paired V103/V105 launcher.

Unlike V115 pure-GCS launcher, supports V105 RF-stress peer+data-mule
without falling back to V81's dangerous HISTORICAL V77+hybrid defaults.
NO training by default: print a fully validated execution plan.
Actual training requires --execute AND two explicit scope acknowledgements.
V133 canonical algorithms and active YAMLs are NEVER modified by this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
CONFIG=ROOT/"research/zhang_xue/configs"
LEARNER=ROOT/"configs/learners/v85_canonical_matd3_masac_baseline.yaml"
RUNNER=ROOT/"scripts/gpu/run_v81_real_rollout.py"
SCENARIOS={
    "v103":(CONFIG/"scenario_v103_ds_only_1km.yaml",
            "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5",
            4.38957709293155e-13,False),
    "v105":(CONFIG/"scenario_v105_ds_rf_stress_1km.yaml",
            "3ee084e793716baa9ea83d842af0b51345690fdb8156ab0e5c527739ad033b76",
            4.0e-11,True),
}
LEARNER_SHA="f75ab58ad939ae829225ca65f623ed4d289d52bc89c7b9f03745d84482138e94"

def digest(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate_config(profile:str,*,_scenario:Path|None=None,
                    _learner:Path|None=None)->dict:
    from zhang_xue.configuration.loader import load_scenario
    if profile not in SCENARIOS:
        raise ValueError("only pinned v103 and v105")
    path,expected,noise,peer=SCENARIOS[profile]
    path=path if _scenario is None else _scenario
    lp=LEARNER if _learner is None else _learner
    if digest(path)!=expected:
        raise ValueError("V135 scenario SHA256 mismatch for pinned "+profile)
    if digest(lp)!=LEARNER_SHA:
        raise ValueError("V135 canonical learner SHA256 mismatch")
    c=load_scenario(path)
    must={
        "belief_inference_mode":"dempster_shafer",
        "ds_fusion_mode":"sum",
        "static_evidence_mode":"raw_u16_count",
        "ds_aoi_eta":0.0,
        "exploration_reward_mode":"first_visit",
        "enable_tx_power_control":False,
        "tx_power_w":0.1,
        "comm_action_mode":"compact_3",
        "num_uavs":6,
        "grid_w":20,
        "num_targets":15,
        "map_size_m":1000.0,
        "uav_alt_m":50.0,
        "safety_horizon_s":900,
        "enable_peer_dissemination":peer,
        "enable_data_mule_forwarding":peer,
        "mac_noise_power_w":noise,
        "obs_schema_v2":True,
    }
    for field,exp in must.items():
        val=getattr(c,field)
        if val!=exp:
            raise ValueError(f"V135 frozen scenario {profile}.{field}: {val!r} != {exp!r}")
    return dict(profile=profile,scenario=str(path),scenario_SHA256=expected,
                learner_config=str(lp),learner_SHA256=LEARNER_SHA,
                algorithm_mode="canonical_continuous",action_dim=2,
                comm_policy="event_driven_local_compact3_nonlearned",
                tx_power_w=0.1,enable_peer=peer,enable_data_mule=peer,
                noise_power_w=noise,belief="dempster_shafer",
                no_runtime_Bayesian=True)

def create_plan(args:argparse.Namespace)->tuple[list[str],dict]:
    about=validate_config(args.profile)
    if args.envs<1 or args.batch_size<1 or args.steps<1:
        raise ValueError("positive envs, minibatch and steps required")
    if args.replay_capacity<args.batch_size or args.updates_per_step<1:
        raise ValueError("replay >= batch; updates_per_step positive")
    if args.log_interval<1:
        raise ValueError("--log-interval must be at least 1 (zero modulo in runner)")
    if args.learning_starts<0 or args.eval_episodes<0 or args.validation_episodes<0:
        raise ValueError("learning-starts and evaluation episode counts must be nonnegative")
    if args.eval_interval and args.validation_episodes<1:
        raise ValueError("positive validation-episodes required by eval-interval")
    if args.eval_interval<0 or args.checkpoint_interval<0 or args.uniform_warmup<0:
        raise ValueError("intervals and uniform_warmup nonnegative")
    if args.eval_seed in (args.seed,args.validation_seed) or args.seed==args.validation_seed:
        raise ValueError("distinct training/validation/heldout seeds mandatory")
    if args.eval_interval and not args.save_checkpoint:
        raise ValueError("validation requires atomic model checkpoint")
    if args.checkpoint_interval and not args.save_checkpoint:
        raise ValueError("resume/periodic saving needs model checkpoint")
    if args.resume:
        if args.checkpoint_interval<1:
            raise ValueError("resume requires --checkpoint-interval at least 1")
        if args.save_checkpoint is None:
            raise ValueError("resume requires --save-checkpoint for model/full-state output")
        if not args.resume.is_file():
            raise FileNotFoundError("resume full-state file missing: "+str(args.resume))
        if args.resume.resolve()==args.save_checkpoint.resolve():
            raise ValueError("resume full-state file must differ from model checkpoint")
    if args.uniform_warmup:
        if args.algorithm!="matd3":
            raise ValueError("uniform MATD3 collection only")
        if ((args.uniform_warmup+args.envs-1)//args.envs)*args.envs>args.learning_starts:
            raise ValueError("uniform warmup must precede gradient updates")
    if any(path.exists() for path in (
        args.output,args.output.with_suffix(".progress.jsonl"),
        args.output.with_suffix(".validation.jsonl"))):
        raise ValueError("refuse to overwrite existing run output")
    model_checksum=digest(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py")
    runner_checksum=digest(RUNNER)
    about.update(
        algorithm=args.algorithm,seed=args.seed,envs=args.envs,
        batch=args.batch_size,steps_requested=args.steps,updates_per_step=args.updates_per_step,
        actor_file_sha256=model_checksum,delegated_runner_sha256=runner_checksum,
        scientific_network_packet_event_parity_verified=False,
        empirical_sensor_calibration_verified=False,
        benchmark_category="pinned synthetic DS-only surrogate, not field-validated",
        replay_window_vector_steps=args.replay_capacity//args.envs,
        replay_horizon_fraction=args.replay_capacity/(args.envs*900),
        optimizer_updates_per_transition=args.updates_per_step/args.envs,
        execution_requested=bool(getattr(args,"execute",False)),
        execution_status="VALIDATED_NOT_YET_EXECUTED",
        executed=False,
    )
    cmd=[
        sys.executable,str(RUNNER),"--algorithm",args.algorithm,
        "--scenario",about["scenario"],"--learner-config",str(LEARNER),
        "--baseline-mode","canonical_continuous",
        "--replay-action-mode","raw","--allow-experimental-physics",
        "--envs",str(args.envs),"--batch-size",str(args.batch_size),
        "--steps",str(args.steps),"--learning-starts",str(args.learning_starts),
        "--replay-capacity",str(args.replay_capacity),
        "--updates-per-step",str(args.updates_per_step),
        "--log-interval",str(args.log_interval),
        "--seed",str(args.seed),"--eval-seed",str(args.eval_seed),
        "--validation-seed",str(args.validation_seed),
        "--validation-episodes",str(args.validation_episodes),
        "--eval-episodes",str(args.eval_episodes),
        "--eval-interval",str(args.eval_interval),
        "--checkpoint-interval",str(args.checkpoint_interval),
        "--uniform-warmup",str(args.uniform_warmup),
        "--world-device",args.device,"--learner-device",args.device,
        "--output",str(args.output),
    ]
    if getattr(args,"forensic_reward_log",False):
        cmd.append("--forensic-reward-log")
    if getattr(args,"forensic_optimizer_log",False):
        cmd.append("--forensic-optimizer-log")
    if getattr(args,"save_validation_snapshots",False):
        if not args.eval_interval or not args.save_checkpoint:
            raise ValueError("--save-validation-snapshots requires eval interval and --save-checkpoint")
        cmd.append("--save-validation-snapshots")
    if args.save_checkpoint:
        cmd+=["--save-checkpoint",str(args.save_checkpoint)]
    if args.resume:
        cmd+=["--resume",str(args.resume)]
    return cmd,about

def main(argv:list[str]|None=None)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile",choices=tuple(SCENARIOS),required=True)
    ap.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    ap.add_argument("--seed",type=int,default=44)
    ap.add_argument("--envs",type=int,default=2048)
    ap.add_argument("--batch-size",type=int,default=4096)
    ap.add_argument("--steps",type=int,default=900)
    ap.add_argument("--replay-capacity",type=int,default=65536)
    ap.add_argument("--learning-starts",type=int,default=4096)
    ap.add_argument("--updates-per-step",type=int,default=1)
    ap.add_argument("--log-interval",type=int,default=30)
    ap.add_argument("--eval-episodes",type=int,default=0)
    ap.add_argument("--eval-seed",type=int,default=10044)
    ap.add_argument("--validation-seed",type=int,default=20044)
    ap.add_argument("--validation-episodes",type=int,default=4)
    ap.add_argument("--eval-interval",type=int,default=0)
    ap.add_argument("--checkpoint-interval",type=int,default=0)
    ap.add_argument("--save-checkpoint",type=Path)
    ap.add_argument("--save-validation-snapshots",action="store_true",
                    help="Store one immutable .pt checkpoint per validation point; budget disk before use")
    ap.add_argument("--forensic-optimizer-log",action="store_true",
                    help="Store every canonical learner.update metric in a separate append-only log")
    ap.add_argument("--forensic-reward-log",action="store_true",
                    help="Store each vector tick reward aggregates to HF forensic logs")
    ap.add_argument("--resume",type=Path)
    ap.add_argument("--uniform-warmup",type=int,default=0)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--execute",action="store_true",
                    help="Only after formal scope lock; default only prints the plan")
    ap.add_argument("--accept-synthetic-scope",action="store_true")
    ap.add_argument("--accept-physics-limitations",action="store_true")
    raw_cli=list(sys.argv[1:] if argv is None else argv)
    args=ap.parse_args(raw_cli)
    try:
        cmd,about=create_plan(args)
    except (OSError,ValueError) as e:
        ap.error(str(e))
    about["command"]=cmd
    print("V135_PINNED_CANONICAL_DS_PLAN",json.dumps(about,ensure_ascii=False,sort_keys=True))
    print("V135_COMMAND",shlex.join(cmd),flush=True)
    if not args.execute:
        print("V135_DRY_RUN_ONLY: 0 training steps; no checkpoint written.")
        return 0
    if not (args.accept_synthetic_scope and args.accept_physics_limitations):
        ap.error("--execute requires BOTH --accept-synthetic-scope and --accept-physics-limitations")
    # C031: execution with implicit E2048/B4096/U1/65k was an easy-to-miss
    # shallow replay and update-per-transition trap. Require the caller to
    # choose and attest EVERY material compute knob for real training.
    must_supply=("--envs","--batch-size","--replay-capacity",
                 "--updates-per-step","--learning-starts")
    absent=[flag for flag in must_supply if flag not in raw_cli]
    if absent:
        ap.error("--execute requires explicit replay/training budget flags: "+", ".join(absent))
    print("V136_EXECUTION_STARTED",json.dumps({
        "execution_requested":True,"executed":False,
        "world_seed":args.seed,"profile":args.profile,
        "vector_steps_requested":args.steps,
        "runner_command":cmd,
    },sort_keys=True),flush=True)
    rc=int(subprocess.run(cmd,cwd=ROOT,check=False).returncode)
    print("V136_EXECUTION_FINISHED",json.dumps({
        "execution_requested":True,"executed":True,
        "runner_exit_code":rc,"runner_completed_successfully":rc==0,
        "run_output_path":str(args.output)
    },sort_keys=True),flush=True)
    return rc

if __name__=="__main__":
    raise SystemExit(main())
