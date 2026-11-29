#!/usr/bin/env python3
"""V157: --steps is the maximum simulation steps per episode, --episodes is episode count.
One episode may run up to 1000 steps. This uses a separate versioned scenario.
Only --execute begins actual billable training; default mode prints dry-run plans.
"""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,subprocess,sys,time,uuid
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
RUNNER=BASE/"scripts/gpu/run_v151_episode_rollout.py"
MIRROR=BASE/"scripts/gpu/v151_tracking.py"
V157=BASE/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
CANONICAL=BASE/"uav_network/algorithms/baselines/canonical_continuous.py"
# The V157 canonical baseline actually dispatches to these masked derivatives
# (MATD3->V147, MASAC per-agent alpha->V149). Pin their bytes as well.
V147=BASE/"uav_network/algorithms/baselines/v147_masked_continuous.py"
V149=BASE/"uav_network/algorithms/baselines/v149_masked_continuous.py"
V149_ADAM=BASE/"uav_network/algorithms/baselines/v149_per_coordinate_adam.py"
LEARNER_CFG=BASE/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"
EXPECTED_V157="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"
EXPECTED_CANONICAL="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
EXPECTED_V147="6a99bcb8fcccd12b124fc9d3c18c69ac906cd4891de5ded28232dab82b778e6a"
EXPECTED_V149="a04e0b97eec589801021ac9147509d8f30f55ed9c7d3a5289ddaa491643f4565"
EXPECTED_V149_ADAM="a763f5e0e122456a0785a468682da682fa3b6e5fcdb5d81b0831ba4bef179458"
EXPECTED_LEARNER_CFG="81a48670d46867367809c05c1fd3396e68ad7e6784bedb4e408f255335b8889c"
def hashfile(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def preflight(args):
    for p in (RUNNER,MIRROR,V157,CANONICAL,V147,V149,V149_ADAM,LEARNER_CFG):
        if not p.is_file():raise FileNotFoundError(p)
    if hashfile(V157)!=EXPECTED_V157:raise RuntimeError("Frozen V157 scenario SHA changed")
    if hashfile(CANONICAL)!=EXPECTED_CANONICAL:raise RuntimeError("Frozen canonical learner SHA changed")
    if hashfile(V147)!=EXPECTED_V147:raise RuntimeError("Frozen V147 masked MATD3 learner SHA changed")
    if hashfile(V149)!=EXPECTED_V149:raise RuntimeError("Frozen V149 per-agent-alpha MASAC learner SHA changed")
    if hashfile(V149_ADAM)!=EXPECTED_V149_ADAM:raise RuntimeError("Frozen V149 per-coordinate Adam SHA changed")
    if hashfile(LEARNER_CFG)!=EXPECTED_LEARNER_CFG:raise RuntimeError("Frozen V145 learner config YAML SHA changed")
    if args.execute:
        free=shutil.disk_usage(args.runs_dir).free
        # 3 model snapshots + best + final ~0.9 GiB/algorithm, model has 183MiB.
        if free<5*1024**3:raise RuntimeError("Need at least 5GiB free disk for model-only checkpointing")
    if args.require_online and not os.getenv("WANDB_API_KEY"):
        raise RuntimeError("W&B online requested but WANDB_API_KEY is missing; use --offline-ok if willing to train locally + sync later")
    if args.require_online and not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF online requested but HF_TOKEN is missing; use --offline-ok if willing to make local HF ZIP shards")
    if args.envs!=1024 or args.batch_size!=2048 or args.replay_capacity!=500000:
        raise RuntimeError("Scope locked to E1024/B2048/R500K CPU; do not change experiment budget")
def command(args,alg,folder):
    cmd=[sys.executable,str(RUNNER),
        "--algorithm",alg,
        "--scenario",str(V157),
        "--learner-config",str(BASE/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"),
        "--baseline-mode","canonical_continuous",
        "--episodes",str(args.episodes),
        "--episode-steps",str(args.episode_steps),
        "--validation-every-episodes",str(args.validation_every_episodes),
        "--validation-episodes",str(args.validation_episodes),
        "--eval-episodes",str(args.eval_episodes),
        "--keep-model-snapshots",str(args.keep_snapshots),
        "--envs",str(args.envs),
        "--batch-size",str(args.batch_size),
        "--learning-starts",str(args.learning_starts),
        "--updates-per-step",str(args.updates_per_step),
        "--replay-capacity",str(args.replay_capacity),
        "--replay-device","cpu",
        "--seed",str(args.seed),
        "--validation-seed",str(args.seed+100000),
        "--eval-seed",str(args.seed+200000),
        "--log-interval",str(args.log_interval),
        "--checkpoint-interval","0",
        "--no-compile-networks",
        "--replay-action-mode","raw",
        "--save-validation-snapshots",
        "--forensic-optimizer-log",
        "--forensic-reward-log",
        "--save-checkpoint",str(folder/"model.pt"),
        "--output",str(folder/"result.json"),
        "--allow-experimental-physics"]
    if alg=="masac" and args.v149_per_agent_alpha:cmd+=["--v149-per-agent-alpha"]
    if alg=="matd3" and args.v149_per_agent_alpha:cmd+=["--v147-inactive-agent-mask"]
    if alg=="matd3" and args.matd3_uniform_warmup:
        cmd+=["--uniform-warmup-transitions",str(args.matd3_uniform_warmup)]
    return cmd
def monitor_command(args,alg,folder,run_id):
    cmd=[sys.executable,str(MIRROR),
       "--result",str(folder/"result.json"),"--run-id",run_id,
       "--algorithm",alg,"--seed",str(args.seed),
       "--scenario-label","V157","--scenario-path",str(V157),
       "--scenario-sha256",EXPECTED_V157,
       "--train-episodes",str(args.episodes),
       "--episode-steps",str(args.episode_steps),
       "--validation-episodes",str(args.validation_episodes),
       "--test-episodes",str(args.eval_episodes),
       "--envs",str(args.envs),"--batch-size",str(args.batch_size),
       "--replay-capacity",str(args.replay_capacity),
       "--wandb-entity",args.wandb_entity,"--wandb-project",args.wandb_project,
       "--hf-repo",args.hf_repo,
       "--archive-interval-sec",str(args.hf_archive_interval),
       "--follow","--poll-sec","5"]
    if alg=="masac" and args.v149_per_agent_alpha:cmd+=["--v149-per-agent-alpha"]
    if alg=="matd3" and args.v149_per_agent_alpha:cmd+=["--v147-inactive-agent-mask"]
    return cmd
def launch_one(args,alg):
    run_id="v157"+uuid.uuid4().hex[:12]
    name=f"v157_{alg}_seed{args.seed}_ep{args.episodes}_{run_id}"
    folder=args.runs_dir/name
    if args.execute:folder.mkdir(parents=True,exist_ok=False)
    plan={"run_id":run_id,"algorithm":alg,"seed":args.seed,
          "scenario_version":"V157", "scenario_path":str(V157),
          "scenario_sha256":EXPECTED_V157,
          "episodes":args.episodes, "steps":args.steps,
          "training_target_episodes":args.episodes,
          "max_episode_steps":args.episode_steps,
          "step_definition":"one 1-second environment transition; maximum per episode, not global vector steps",
          "internal_vector_step_ceiling":((args.episodes+args.envs-1)//args.envs)*args.steps,
          "validation_every_train_episodes":args.validation_every_episodes,
          "validation_episodes":args.validation_episodes,"final_heldout_episodes":args.eval_episodes,
          "checkpoint_policy":"best+final+last3 model only; full state OFF on 32GiB disk",
          "training_command":command(args,alg,folder),
          "tracking_command":monitor_command(args,alg,folder,run_id),
          "wandb_mode":"online" if os.getenv("WANDB_API_KEY") else "offline",
          "hf_mode":"online" if os.getenv("HF_TOKEN") else "local_zip_only"}
    if not args.execute:
        print(json.dumps(plan,indent=2));return 0
    (folder/"execution_plan.json").write_text(json.dumps(plan,indent=2))
    env=os.environ.copy()
    env["PYTHONPATH"]=str(BASE)+os.pathsep+str(BASE/"research/zhang_xue/src")+os.pathsep+env.get("PYTHONPATH","")
    with (folder/"training.stdout.log").open("a") as trainlog, (folder/"tracking.stdout.log").open("a") as trackinglog:
        tracking=subprocess.Popen(monitor_command(args,alg,folder,run_id),
                                  cwd=str(BASE),env=env,stdout=trackinglog,
                                  stderr=subprocess.STDOUT)
        try:
            process=subprocess.Popen(command(args,alg,folder),
                                     cwd=str(BASE),env=env,stdout=trainlog,
                                     stderr=subprocess.STDOUT)
            code=process.wait()
            if code==0:
                # Mirror reads all remaining completed rows on its next poll.
                try:tracking.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    tracking.terminate();tracking.wait(timeout=10)
            else:
                try:tracking.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    tracking.terminate();tracking.wait(timeout=10)
            record={"training_exit_code":code,"mirror_exit_code":tracking.returncode,
                    "run_id":run_id,"algorithm":alg,"folder":str(folder),
                    "wandb_online":bool(os.environ.get("WANDB_API_KEY")),
                    "hf_online":bool(os.environ.get("HF_TOKEN"))}
            (folder/"supervisor_result.json").write_text(json.dumps(record,indent=2))
            print(json.dumps(record,indent=2),flush=True)
            return code if code else (0 if tracking.returncode==0 else 5)
        finally:
            if tracking.poll() is None:tracking.terminate()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm",choices=("matd3","masac","both"),default="masac")
    p.add_argument("--execute",action="store_true",help="Explicitly start billed long training (default plan only)")
    p.add_argument("--offline-ok",action="store_true",help="Allow local W&B offline + HF ZIP shards if secrets missing")
    p.add_argument("--episodes","--episode",type=int,default=20000,help="Number of completed training episodes")
    p.add_argument("--steps","--step",type=int,default=1000,help="Maximum steps PER episode (= horizon); V157 scenario is 1000")
    p.add_argument("--validation-every-episodes",type=int,default=1000)
    p.add_argument("--validation-episodes",type=int,default=100)
    p.add_argument("--eval-episodes",type=int,default=1000)
    p.add_argument("--keep-snapshots",type=int,default=3)
    p.add_argument("--envs",type=int,default=1024)
    p.add_argument("--batch-size",type=int,default=2048)
    p.add_argument("--replay-capacity",type=int,default=500000)
    p.add_argument("--learning-starts",type=int,default=131072)
    p.add_argument("--updates-per-step",type=int,default=4)
    p.add_argument("--log-interval",type=int,default=100)
    p.add_argument("--matd3-uniform-warmup",type=int,default=131072)
    p.add_argument("--v149-per-agent-alpha",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--runs-dir",type=Path,default=BASE/"outputs/v157_runs")
    p.add_argument("--wandb-entity",default="truongdaoanhduy-uit")
    p.add_argument("--wandb-project",default="uav_search_target")
    p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
    p.add_argument("--hf-archive-interval",type=float,default=600)
    args=p.parse_args()
    args.require_online=not args.offline_ok
    if (args.episodes<1 or args.steps<1
        or args.validation_every_episodes<1 or args.validation_episodes<1
        or args.eval_episodes<1 or args.keep_snapshots<1):
        p.error("All episode and snapshot settings must be positive")
    from v156_step_contract import resolve_episode_steps
    try:
        args.episode_steps = resolve_episode_steps(V157, args.steps)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.execute:
        args.runs_dir.mkdir(parents=True,exist_ok=True)
    preflight(args)
    seq=["masac","matd3"] if args.algorithm=="both" else [args.algorithm]
    for alg in seq:
        rc=launch_one(args,alg)
        if rc:return rc
    return 0
if __name__=="__main__":raise SystemExit(main())
