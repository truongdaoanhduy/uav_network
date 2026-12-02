"""Immutable V176 canonical XY-actor bank. Checkpoints at 0,100,200,...,final.

This module owns ONLY actor inference weights and an auditable SHA manifest.
It is not a full-state resume checkpoint and does not change the learner.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid


def digest(path: Path) -> str:
    sha=hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()


def expected_steps(final_step: int, stride: int) -> list[int]:
    if type(final_step) is not int or final_step < 0 or type(stride) is not int or stride < 1:
        raise ValueError("Invalid exact actor snapshot vector-step cadence")
    grid=list(range(0,final_step+1,stride))
    if grid[-1] != final_step:
        grid.append(final_step)
    return grid


def atomic_manifest(root: Path, data: dict) -> None:
    target=root/"manifest.json"
    temporary=root/("manifest."+uuid.uuid4().hex+".tmp")
    try:
        temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        os.replace(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)


class ActorBank:
    def __init__(self, root: Path, algorithm: str, stride: int, *, envs:int=1024):
        if algorithm not in ("matd3","masac") or stride<1 or type(envs) is not int or envs<1:
            raise ValueError("Noncanonical algorithm / snapshot schedule")
        self.root=Path(root)
        if self.root.exists():
            raise FileExistsError("Refuse to reuse an existing actor snapshot bank")
        self.root.mkdir(parents=True)
        self.manifest=dict(schema="V176_CANONICAL_ACTOR_ONLY",algorithm=algorithm,
                           stride_vector_steps=int(stride),scenario="V157_DS_XY2",
                           comparison_paired=True,validation_split="after_training",
                           snapshots=[],complete=False,final_step=None,envs=envs)
        atomic_manifest(self.root,self.manifest)

    def capture(self,learner,vector_step:int,*,episodes:int,final:bool=False) -> bool:
        if not isinstance(vector_step,int) or vector_step<0 or episodes<0:
            raise ValueError("Negative/invalid snapshot progress")
        if learner.algorithm!=self.manifest["algorithm"] or learner.baseline_mode!="canonical_continuous":
            raise ValueError("Refuse noncanonical Actor checkpoint")
        if (learner.obs_dim,learner.state_dim,learner.num_uavs,learner.act_dim)!=(553,3318,6,2):
            raise ValueError("Refuse altered observation/action or swarm size")
        steps=[r["vector_step"] for r in self.manifest["snapshots"]]
        if steps and vector_step < steps[-1]:
            raise ValueError("Nonmonotonic Actor snapshot vector steps")
        if vector_step == (steps[-1] if steps else -1):
            if final:
                self.manifest["complete"]=True
                self.manifest["final_step"]=vector_step
                self.manifest["snapshots"][-1]["final"]=True
                atomic_manifest(self.root,self.manifest)
            return False
        if not final and vector_step%self.manifest["stride_vector_steps"]:
            return False
        if self.manifest["complete"]:
            raise ValueError("Cannot append snapshot after final")
        if vector_step!=0 and not steps:
            raise ValueError("Actor bank must begin from step zero")
        if steps and (vector_step not in expected_steps(vector_step,self.manifest["stride_vector_steps"])):
            raise ValueError("Invalid snapshot cadence")
        import torch
        if any(not torch.isfinite(p).all().item() for p in learner.actors.parameters()):
            raise ValueError("Actor snapshot has nonfinite parameter")
        filename=f"actor_step{vector_step:08d}.pt"
        target=self.root/filename
        if target.exists():
            raise FileExistsError("Immutable Actor snapshot already exists")
        tmp=self.root/(filename+"."+uuid.uuid4().hex+".tmp")
        cfg=learner.config.to_dict()
        if (cfg["continuous_dim"]!=2 or cfg["world"]["num_uavs"]!=6
                or cfg[learner.algorithm]["activation"]!="relu"
                or cfg[learner.algorithm]["actor_layer_norm"]):
            raise ValueError("Frozen canonical actor architecture mismatch")
        shared=bool(getattr(learner,"shared_actor",False))
        if shared and len({id(x) for x in learner.actors})!=1:
            raise ValueError("Shared actor identity broken before snapshot")
        from scripts.gpu.v211_observation_preprocess import SUPPORTED_MODES as MODES
        observation_transform=getattr(learner,'v211_observation_transform','raw')
        if observation_transform not in MODES:
            raise ValueError('Invalid checkpoint observation preprocessing mode')
        payload={
            "v211_observation_transform":observation_transform,
            "format":("v192_shared_actor_" if shared else "v87_canonical_continuous_")+learner.algorithm,
            "sharing":"actor_all_6" if shared else "independent_6",
            "config":cfg,"obs_dim":553,"state_dim":3318,
            "updates":int(learner.updates),
            "actors":{k:t.detach().cpu().clone() for k,t in learner.actors[0].state_dict().items()}
                      if shared else {k:t.detach().cpu().clone() for k,t in learner.actors.state_dict().items()},
        }
        try:
            torch.save(payload,tmp)
            os.replace(tmp,target)
        finally:
            tmp.unlink(missing_ok=True)
        row=dict(file=filename,sha256=digest(target),kind="actor_only",
                 bytes=target.stat().st_size,vector_step=vector_step,
                 true_transitions=vector_step*self.manifest["envs"],
                 training_episodes_completed=int(episodes),
                 actor_updates=int(learner.updates),final=bool(final),
                 parameter_sharing="actor_all_6" if shared else "independent_6")
        self.manifest["snapshots"].append(row)
        if final:
            self.manifest["complete"]=True
            self.manifest["final_step"]=vector_step
        atomic_manifest(self.root,self.manifest)
        return True


def read_manifest(root: Path,*,required_final_step:int|None=None)->dict:
    root=Path(root)
    data=json.loads((root/"manifest.json").read_text())
    if (data.get("schema")!="V176_CANONICAL_ACTOR_ONLY"
        or data.get("algorithm") not in ("matd3","masac")
        or data.get("scenario")!="V157_DS_XY2"
        or not isinstance(data.get("stride_vector_steps"),int)
        or data["stride_vector_steps"]<1
        or not data.get("comparison_paired") is True):
        raise ValueError("Invalid frozen deferred Actor bank manifest")
    # Backwards-compatibility: V179 immutable banks have no envs field.
    envs=data.get("envs",1024)
    if type(envs) is not int or envs not in (512,1024,2048,4096):
        raise ValueError("Invalid deferred Actor bank environment count")
    rows=data.get("snapshots")
    if not isinstance(rows,list) or not rows:
        raise ValueError("Empty Actor bank")
    if [r["vector_step"] for r in rows]!=expected_steps(
            rows[-1]["vector_step"],data["stride_vector_steps"]):
        raise ValueError("Missing exact Actor snapshot cadence grid")
    if required_final_step is not None and rows[-1]["vector_step"]!=required_final_step:
        raise ValueError("Actor bank missing required final vector step")
    if not data.get("complete") or data.get("final_step")!=rows[-1]["vector_step"] or not rows[-1]["final"]:
        raise ValueError("Incomplete deferred Actor snapshot bank")
    sharing_modes={row.get("parameter_sharing","independent_6") for row in rows}
    if len(sharing_modes)!=1 or not sharing_modes.issubset({"independent_6","actor_all_6"}):
        raise ValueError("Actor bank has mixed or unknown parameter sharing formats")
    names=set()
    for row in rows:
        filename=row["file"]
        if (not isinstance(filename,str) or filename!=f'actor_step{row["vector_step"]:08d}.pt'
            or filename in names):
            raise ValueError("Actor bank path/step mismatch")
        names.add(filename)
        path=root/filename
        if not path.is_file() or digest(path)!=row.get("sha256") or path.stat().st_size!=row["bytes"]:
            raise ValueError("Actor snapshot SHA/hash/size mutated or missing")
        if row.get("parameter_sharing","independent_6") not in ("actor_all_6","independent_6"):
            raise ValueError("Invalid parameter sharing manifest")
        if (row.get("kind")!="actor_only" or
            row.get("true_transitions")!=row["vector_step"]*envs):
            raise ValueError("Actor snapshot metadata mismatch")
    return data

def begin_run(args,learner,result):
    if not args.deferred_actor_every_vector_steps:
        return None
    from scripts.gpu.v177_model_metrics import model_parameter_counts
    result["model_parameter_summary"]=model_parameter_counts(learner)
    result["ds_metrics_required"]=True
    # Make static model sizing visible on W&B while training is still active.
    sidecar=args.output.with_suffix(".model_params.json")
    if sidecar.exists():
        raise FileExistsError("Refuse overwrite of existing model parameter sidecar")
    temp=sidecar.with_name(sidecar.name+"."+uuid.uuid4().hex+".tmp")
    try:
        temp.write_text(json.dumps(result["model_parameter_summary"],sort_keys=True)+"\n")
        os.replace(temp,sidecar)
    finally:
        temp.unlink(missing_ok=True)
    bank=ActorBank(args.deferred_actor_dir,args.algorithm,
                   args.deferred_actor_every_vector_steps,envs=getattr(args,"envs",1024))
    bank.capture(learner,0,episodes=0)
    result["deferred_actor_bank_manifest"]=str(bank.root/"manifest.json")
    return bank


def verify_run(bank,result):
    if bank is None:
        return
    verified=read_manifest(bank.root,required_final_step=int(result["world_steps"]))
    result["deferred_actor_snapshot_count"]=len(verified["snapshots"])
    result["deferred_actor_snapshots_complete"]=True


def completed_episode_metrics(tracker,completed,new_count):
    from scripts.gpu.v177_model_metrics import completed_episode_fields
    return completed_episode_fields(tracker,completed=completed,new_count=new_count)
