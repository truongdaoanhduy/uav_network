"""V176 after-training, same-seed paired Val100 each Actor; best-only Test1000.

No data leakage: all checkpoints use identical 100 validation seed-worlds;
the final 1000 held-out test environments are scored ONCE, after best selection.
Only immutable frozen canonical XY actors are loaded; no learner updates.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from scripts.gpu.v176_actor_bank import read_manifest,digest
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint,policy_actions
from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
from scripts.gpu.p02_run_state import validation_rank
from scripts.gpu import v173_canonical_baseline_launch as frozen


# Stable complete-episode metrics produced by CompletedEpisodeTracker.
# The four DS fields are required for newly captured V178+ Actor banks.
CORE_EVAL_METRICS=(
    "return","length","gcs_delivery_pct","false_confirmed_cells",
    "team_coverage_pct","team_coverage_legal_pct",
    "gcs_delivered_coverage_pct","gcs_delivered_coverage_legal_pct",
    "battery_pct","full15_success","safety_failed",
)
DS_EVAL_METRICS=(
    "local_targets_found","local_target_discovery_pct",
    "ds_uav_ignorance_legal_mean","ds_gcs_ignorance_legal_mean",
)


def validate_eval_result(data:dict,*,episodes:int,seed:int,require_local_ds:bool=False)->bool:
    if data.get("deterministic") is not True or data.get("eval_seed")!=seed:
        raise ValueError("Validation/test deterministic seed mismatch")
    if int(data.get("completed_episodes",-1))!=episodes or int(data.get("eval_episodes_requested",-1))!=episodes:
        raise ValueError("incomplete or overflow evaluation episodes")
    keys=CORE_EVAL_METRICS+(DS_EVAL_METRICS if require_local_ds else ())
    values=data.get("metrics")
    if not isinstance(values,dict):
        raise ValueError("missing evaluation metrics dictionary")
    for key in keys:
        metric=values.get(key)
        if not isinstance(metric,dict) or type(metric.get("count")) is not int or metric["count"]!=episodes:
            raise ValueError("incomplete per-metric validation: "+key)
        for stat in ("mean","iqm","median","std","min","max"):
            try:
                value=float(metric[stat])
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError("incomplete per-metric statistic: "+key+"/"+stat) from exc
            if not math.isfinite(value):
                raise ValueError("Nonfinite evaluation metric: "+key+"/"+stat)
        if metric["std"]<0 or metric["min"]>metric["max"]:
            raise ValueError("Invalid evaluation metric range: "+key)
    records=data.get("episode_records")
    if records is not None:
        if not isinstance(records,dict):
            raise ValueError("Invalid per-episode records")
        for key in keys:
            values_per_episode=records.get(key)
            if not isinstance(values_per_episode,list) or len(values_per_episode)!=episodes:
                raise ValueError("Incomplete per-episode records: "+key)
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in values_per_episode):
                raise ValueError("Nonfinite per-episode records: "+key)
    return True


def select_best(rows:list[dict])->dict:
    if not rows:
        raise ValueError("Cannot choose best without validation")
    # Lexicographic mission-first canonical V173 rank, stable earliest-step tie.
    # The held-out test MUST NOT appear here.
    ranked=sorted(rows,key=lambda r:(validation_rank(r["evaluation"]),
                                    -int(r["vector_step"])),reverse=True)
    return ranked[0]


class CanonicalActorAdapter:
    def __init__(self,path:Path,algorithm:str,device:str):
        from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
        import torch
        from scripts.gpu.v211_observation_preprocess import SUPPORTED_MODES as MODES
        metadata=torch.load(path,map_location='cpu',weights_only=True)
        self.v211_observation_transform=metadata.get('v211_observation_transform','raw')
        if self.v211_observation_transform not in MODES:
            raise ValueError('Cannot evaluate unknown observation preprocessing')
        self.model=ActorOnlyCheckpoint.load(path,algorithm,device)
        self._event_driven=event_driven_comm_action_torch
        self.device=device

    def act_batch(self,obs,deterministic=False,return_tensors=False,step=0):
        from uav_network.algorithms.core.action_types import Action
        if deterministic is not True:
            raise ValueError("Deferred Actor evaluation must be deterministic")
        import torch
        obs=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
        from scripts.gpu.v211_observation_preprocess import transform
        model_input=transform(obs,self.v211_observation_transform)
        continuous=policy_actions(self.model,model_input)
        destination=self._event_driven(obs)
        if return_tensors:
            return Action(continuous,destination)
        return Action(continuous.cpu().numpy(),destination.cpu().numpy())


def evaluate_one(path:Path,algorithm:str,*,seed:int,episodes:int,
                 world_device:str="cuda:0",learner_device:str="cuda:0")->dict:
    # The post-training subprocess has its own Warp runtime; unlike the
    # training runner, CUDA/Warp is not initialized before evaluation.
    import warp as wp
    wp.init()
    adapter=CanonicalActorAdapter(path,algorithm,learner_device)
    try:
        result=evaluate_policy_heldout(
            adapter,frozen.prior.V157,(),episodes=episodes,eval_seed=seed,
            horizon=1000,world_device=world_device,learner_device=learner_device,
            strict_braking_terminate=False,include_local_ds_metrics=True)
        validate_eval_result(result,episodes=episodes,seed=seed,require_local_ds=True)
        return result
    finally:
        del adapter
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _append_line(path:Path,obj:dict)->None:
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(obj,allow_nan=False,sort_keys=True)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path:Path,obj:dict)->None:
    temp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def execute(*,result:Path,algorithm:str,validation_seed:int,test_seed:int,
            validation_episodes:int=100,test_episodes:int=1000,
            world_device:str="cuda:0",learner_device:str="cuda:0")->dict:
    if (validation_episodes!=100 or test_episodes!=1000 or validation_seed==test_seed):
        raise ValueError("V176 requires EXACT Val100 paired, held-out Test1000")
    if not all(frozen.frozen_pin_checks().values()):
        raise RuntimeError("Frozen scenario/algorithm SHA drift")
    result=Path(result)
    job=json.loads(result.read_text())
    stride=int(job.get("deferred_actor_snapshot_every_vector_steps",-1))
    from scripts.gpu.v200_flexible_config import ALLOWED_SNAPSHOT_STRIDE
    if (job.get("status")!="V84_ROLLOUT_COMPLETED"
        or stride not in ALLOWED_SNAPSHOT_STRIDE
        or not job.get("deferred_actor_snapshots_complete")
        or job.get("algorithm")!=algorithm
        or job.get("validation_history")
        or job.get("heldout_evaluation")
        or job.get("validation_every_episodes")!=0):
        raise ValueError("Invalid completed training for deferred Val100/Test1000")
    training_total=int(job["world_steps"])
    target=int(job["train_episode_target"])
    if target not in (11000,20000) or int(job["training_episodes_completed"])<target:
        raise ValueError(f"Training {target} episode budget incomplete")
    bank_dir=Path(job["deferred_actor_dir"])
    manifest=read_manifest(bank_dir,required_final_step=training_total)
    if manifest["algorithm"]!=algorithm or manifest["stride_vector_steps"]!=stride:
        raise ValueError("Algorithm/schedule mismatch in immutable Actor bank")
    if validation_seed!=int(job["seed"])+100000 or test_seed!=int(job["seed"])+200000:
        raise ValueError("Train/validation/test must use the canonical distinct seed banks")
    ds_required=bool(job.get("ds_metrics_required",False))
    val_path=result.with_suffix(".validation.jsonl")
    rows=[]
    if val_path.is_file():
        for line in val_path.read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line)
            index=len(rows)
            expected=manifest["snapshots"][index] if index<len(manifest["snapshots"]) else None
            if (expected is None or int(row.get("vector_step",-1))!=expected["vector_step"]
                or row.get("model_snapshot_sha256")!=expected["sha256"]
                or row.get("model_snapshot_path")!=str(bank_dir/expected["file"])):
                raise ValueError("Invalid/deleted/reordered validation journal")
            validate_eval_result(row["evaluation"],episodes=100,seed=validation_seed,
                                 require_local_ds=ds_required)
            rows.append(row)
    for source in manifest["snapshots"][len(rows):]:
        path=bank_dir/source["file"]
        if digest(path)!=source["sha256"]:
            raise ValueError("Actor snapshot hash changed during validation")
        evaluation=evaluate_one(path,algorithm,seed=validation_seed,episodes=100,
                                world_device=world_device,learner_device=learner_device)
        row={"training_episodes_completed":source["training_episodes_completed"],
             "episode_step_limit":1000,"validation_episodes_requested":100,
             "vector_step":source["vector_step"],
             "true_transition_count":source["true_transitions"],
             "world_seed":int(job["seed"]),"envs":int(job.get("envs",1024)),"algorithm":algorithm,
             "score_rank":list(validation_rank(evaluation)),"evaluation":evaluation,
             "model_snapshot_path":str(path),
             "model_snapshot_sha256":source["sha256"],
             "model_snapshot_bytes":source["bytes"],
             "comparison_paired":True,"source":"V176_POST_TRAIN_SAME_SEED"}
        _append_line(val_path,row)
        rows.append(row)
    if len(rows)!=len(manifest["snapshots"]):
        raise RuntimeError("Insufficient validated Actor snapshots")
    best=select_best(rows)
    selected_path=Path(best["model_snapshot_path"])
    # Best artifact is actor-only, NOT full-state resume. SHA pin is preserved.
    best_path=result.with_name("model.best.pt")
    if best_path.exists() and digest(best_path)!=best["model_snapshot_sha256"]:
        raise FileExistsError("Existing best model with different content")
    if not best_path.exists():
        temp=best_path.with_name(best_path.name+"."+uuid.uuid4().hex+".tmp")
        try:
            shutil.copyfile(selected_path,temp)
            if digest(temp)!=best["model_snapshot_sha256"]:
                raise RuntimeError("Best Actor copy SHA mismatch")
            os.replace(temp,best_path)
        finally:temp.unlink(missing_ok=True)
    # Crash-safe once-only test: persist and verify exact best/seed/episode hash.
    # Resuming a completed Test1000 must NEVER rerun heldout worlds.
    test_path=result.with_name("heldout_test1000.immutable.json")
    if test_path.is_file():
        archived=json.loads(test_path.read_text())
        if (archived.get("selected_actor_sha256")!=digest(best_path)
            or archived.get("validation_best_vector_step")!=best["vector_step"]):
            raise ValueError("Stale Final Test1000 artifact; refuse reuse")
        test=archived["evaluation"]
        validate_eval_result(test,episodes=1000,seed=test_seed,
                             require_local_ds=ds_required)
    else:
        test=evaluate_one(best_path,algorithm,seed=test_seed,episodes=1000,
                          world_device=world_device,learner_device=learner_device)
        # This journal is a private held-out artifact: never use it in rank().
        _atomic_json(test_path,{"selected_actor_sha256":digest(best_path),
                    "validation_best_vector_step":best["vector_step"],"evaluation":test})
    merged=dict(job)
    merged["validation_history"]=rows
    merged["best_validation_checkpoint"]=str(best_path)
    merged["best_validation_score_rank"]=best["score_rank"]
    merged["best_validation_at_vector_step"]=best["vector_step"]
    merged["best_validation_at_training_episode"]=best["training_episodes_completed"]
    merged["heldout_test_model_selection"]="best_validation"
    merged["heldout_test_checkpoint"]=str(best_path)
    merged["heldout_evaluation"]=test
    merged["deferred_evaluation"]=dict(status="COMPLETE",
            actor_snapshots=len(rows),paired=True,validation_seed=validation_seed,
            validation_episodes_per_snapshot=100,test_seed=test_seed,
            final_test_episodes=1000,final_test_checkpoint_sha256=digest(best_path),
            best_vector_step=best["vector_step"])
    _atomic_json(result,merged)
    return merged


def main(argv=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    p.add_argument("--validation-seed",type=int,required=True)
    p.add_argument("--test-seed",type=int,required=True)
    p.add_argument("--validation-episodes",type=int,default=100)
    p.add_argument("--test-episodes",type=int,default=1000)
    p.add_argument("--world-device",default="cuda:0")
    p.add_argument("--learner-device",default="cuda:0")
    args=p.parse_args(argv)
    report=execute(**vars(args))
    print(json.dumps({"status":"COMPLETE",
        "validated_actor_snapshots":len(report["validation_history"]),
        "best_vector_step":report["best_validation_at_vector_step"],
        "final_test_episodes":report["heldout_evaluation"]["completed_episodes"],
        "selected_checkpoint":report["heldout_test_checkpoint"]},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
