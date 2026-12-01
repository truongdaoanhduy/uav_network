#!/usr/bin/env python3
"""Independent V151 live W&B + Hugging Face ZIP shard mirror (no learner side-effects)."""
from __future__ import annotations
import argparse,hashlib,io,json,math,os,re,time,zipfile
from pathlib import Path

STREAMS=("progress","validation","optimizer","reward","test")
ALLOWED=re.compile(r"^[a-zA-Z0-9_.:/-]+$")
SENSITIVE=re.compile(rb"(?:github_pat_|gh[pousr]_|hf_)[A-Za-z0-9_-]{24,}|-----BEGIN (?:OPENSSH|RSA|EC|DSA|PRIVATE) PRIVATE KEY-----")

def digest(blob):return hashlib.sha256(blob).hexdigest()
def atomic_json(path,blob):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".partial")
    tmp.write_text(json.dumps(blob,indent=2,allow_nan=False,sort_keys=True))
    os.replace(tmp,path)
def journal_path(result,stream):return Path(result).with_suffix("."+stream+".jsonl")
def read_new(path,offset):
    path=Path(path)
    if not path.exists():return [],offset,b""
    with path.open("rb") as f:
        f.seek(0,2)
        if f.tell()<offset:raise RuntimeError("JSONL truncated; refuse silent missing records")
        f.seek(offset);raw=f.read()
    end=raw.rfind(b"\n")+1
    if not end:return [],offset,b""
    rows=[]
    for line in raw[:end].splitlines():
        if line.strip():rows.append(json.loads(line))
    return rows,offset+end,raw[:end]
def value(v):
    if isinstance(v,bool):return int(v)
    if isinstance(v,(int,float)) and math.isfinite(float(v)):return float(v)
    return None
def metrics(stream,row,envs):
    x=int(row["true_transition_count"])
    if x!=int(row["vector_step"])*int(envs):raise ValueError("Wrong training frame/transition axis")
    metrics={"time/true_transitions":x,"time/vector_step":int(row["vector_step"])}
    if stream=="progress":
        mapping={"training_reward_mean":"train/step_training_reward_mean",
                 "mean_reward":"train/step_environment_reward_mean",
                 "train_episode_return_mean":"train/episode_return_mean",
                 "train_episode_length_mean":"train/episode_length_mean",
                 "train_episode_delivery_pct_mean":"train/delivery_pct_mean",
                 "train_episode_coverage_pct_mean":"train/coverage_pct_mean",
                 "cumulative_episode_count":"train/completed_episodes",
                 "training_episodes_completed":"train/training_episodes_completed",
                 "shield_cost_mean":"safety/shield_intervention_mean",
                 "episodes_ended":"train/episodes_ended_window",
                 "learning_rate":"optimizer/learning_rate"}
        for source,target in mapping.items():
            v=value(row.get(source))
            if v is not None:metrics[target]=v
        for group,prefix in (("termination_reason_counts","termination"),
                              ("safety_failure_type_counts","safety")):
            for name,v in row.get(group,{}).items():
                if ALLOWED.fullmatch(name) and value(v) is not None:metrics[prefix+"/"+name]=value(v)
    elif stream in ("validation","test"):
        e=row["evaluation"]
        if e["deterministic"] is not True:raise ValueError("nondeterministic validation/test not accepted")
        if int(e["completed_episodes"]) < 1:raise ValueError("No evaluation episodes completed")
        prefix="validation" if stream=="validation" else "test"
        for name in ("return","gcs_delivery_pct","team_coverage_pct",
                     "team_coverage_legal_pct","gcs_delivered_coverage_pct",
                     "gcs_delivered_coverage_legal_pct",
                     "full15_success","false_confirmed_cells","safety_failed",
                     "battery_pct","length",
                     "local_targets_found","local_target_discovery_pct",
                     "ds_uav_ignorance_legal_mean","ds_gcs_ignorance_legal_mean"):
            for stat in ("mean","iqm","std","median"):
                v=value(e["metrics"].get(name,{}).get(stat))
                if v is not None:metrics[f"{prefix}/{name}/{stat}"]=v
        metrics[prefix+"/evaluation_episodes"]=int(e["completed_episodes"])
        v=value(row.get("training_episodes_completed"))
        if v is not None:metrics["time/train_episodes"]=v
    elif stream=="optimizer":
        metrics["time/optimizer_step"]=int(row["optimizer_step"])
        for key,val in row["metrics"].items():
            if ALLOWED.fullmatch(key) and value(val) is not None:
                metrics["optimizer/"+key]=value(val)
    elif stream=="reward":
        for name in ("reward_mean","reward_std","reward_min","reward_max","negative_reward_rows"):
            v=value(row.get(name))
            if v is not None:metrics["reward_trace/"+name]=v
    else:raise ValueError("Unknown JSONL stream")
    return metrics

def archive(stream,raw,start,end,version="V151"):
    if not raw.endswith(b"\n"):raise ValueError("Incomplete archive")
    secret_values=(os.environ.get("WANDB_API_KEY"),os.environ.get("HF_TOKEN"))
    for v in secret_values:
        if v and len(v)>8 and v.encode() in raw:raise ValueError("Credential leaked into archive")
    if SENSITIVE.search(raw):raise ValueError("Possible access token or private key in JSONL")
    meta={"schema":version+"_LOG_SHARD","stream":stream,"start_byte":start,"end_byte":end,
          "raw_sha256":digest(raw),"rows":raw.count(b"\n")}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        z.writestr(stream+".jsonl",raw)
        z.writestr("SHA256_MANIFEST.json",json.dumps(meta,sort_keys=True))
    return buf.getvalue()

class Mirror:
    def __init__(self,args):
        self.a=args;self.result=args.result.resolve()
        self.label=getattr(args,"scenario_label","V151").upper()
        if not re.fullmatch(r"V[0-9]+",self.label):
            raise ValueError("Invalid scenario label")
        self.scenario_path=getattr(args,"scenario_path",None)
        self.scenario_sha256=getattr(args,"scenario_sha256",None)
        if (self.scenario_path is None) != (self.scenario_sha256 is None):
            raise ValueError("Scenario path and SHA256 must be supplied together")
        if self.label!="V151" and self.scenario_path is None:
            raise ValueError("New scenario tracking requires frozen scenario path and SHA256")
        if self.scenario_path is not None:
            if digest(Path(self.scenario_path).read_bytes())!=self.scenario_sha256:
                raise ValueError("Tracker scenario SHA256 mismatch: refuse incorrect W&B/HF provenance")
        self.store=self.result.parent/(self.result.stem+"."+self.label.lower()+"_tracking")
        self.store.mkdir(parents=True,exist_ok=True)
        self.state_path=self.store/"state.json"
        if self.state_path.exists():
            self.state=json.loads(self.state_path.read_text())
        else:
            self.state={"version":self.label,"run_id":args.run_id,
                        "wandb_offset":{k:0 for k in STREAMS},
                        "hf_offset":{k:0 for k in STREAMS},
                        "shards":[],"errors":[],"model_uploads":[]}
        if self.state["run_id"] != args.run_id:raise ValueError("Refuse run-id drift")
        if self.state.get("version")!=self.label:raise ValueError("Refuse scenario-version drift")
        self.wandb=None;self.hf_api=None;self.last_archive=0.0
        self.wandb_mode="disabled";self.hf_mode="local_zip_only"
    def connect(self):
        if self.a.wandb:
            import wandb
            self.wandb_mode="online" if os.environ.get("WANDB_API_KEY") else "offline"
            self.wandb=wandb.init(entity=self.a.wandb_entity,project=self.a.wandb_project,
                id=self.a.run_id,
                name=(f"{self.label}-{self.a.algorithm.upper()}-EP{self.a.train_episodes}"
                      f"-STEP{self.a.episode_steps}-S{self.a.seed}"),
                group=(f"{self.label}-XY2-E{self.a.envs}-B{self.a.batch_size}"
                       f"-R{self.a.replay_capacity}"
                       +( "-DISKMMAP" if getattr(self.a,"replay_backend","cpu_ram")=="disk_mmap" else "")),
                tags=[self.label,"XY2",f"seed{self.a.seed}",
                      f"episode_steps{self.a.episode_steps}",
                      f"validation{self.a.validation_episodes}",
                      f"test{self.a.test_episodes}",self.a.algorithm],
                dir=str(self.store),resume="allow",mode=self.wandb_mode,
                config={"algorithm":self.a.algorithm,"seed":self.a.seed,
                        "target_train_episodes":self.a.train_episodes,
                        "episode_step_limit":self.a.episode_steps,
                        "validation_episodes":self.a.validation_episodes,
                        "test_episodes":self.a.test_episodes,"envs":self.a.envs,
                        "batch_size":self.a.batch_size,"replay_capacity":self.a.replay_capacity,
                        "replay_device":"cpu", "replay_storage_backend":getattr(self.a,"replay_backend","cpu_ram"),
                        "baseline_mode":"canonical_continuous",
                        "v147_inactive_agent_mask":bool(getattr(self.a,"v147_inactive_agent_mask",False)),
                        "v149_per_agent_alpha":bool(getattr(self.a,"v149_per_agent_alpha",False)),
                        "learner_variant":(
                            "v149_masked_continuous" if getattr(self.a,"v149_per_agent_alpha",False)
                            else "v147_masked_continuous" if getattr(self.a,"v147_inactive_agent_mask",False)
                            else "canonical_continuous"),

                        "scenario":self.label+" DS-only XY2; scenario identity verified by hash when supplied",
                        "scenario_lineage":self.label,
                        "scenario_path":str(self.scenario_path) if self.scenario_path else None,
                        "scenario_sha256":self.scenario_sha256,
                        "metric_source":"actual JSONL; no fabricated normalized return"},
                save_code=False)
            self.wandb.define_metric("time/true_transitions")
            for group in ("train","validation","test","optimizer","reward_trace","safety","termination"):
                self.wandb.define_metric(group+"/*",step_metric="time/true_transitions")
        if self.a.hf and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            self.hf_api=HfApi(token=os.environ["HF_TOKEN"])
            self.hf_api.repo_info(repo_id=self.a.hf_repo,repo_type="dataset")
            self.hf_mode="authenticated_dataset"
        atomic_json(self.store/"sink_status.json",{
            "wandb":self.wandb_mode,"hf":self.hf_mode,
            "wandb_entity":self.a.wandb_entity,"wandb_project":self.a.wandb_project,
            "hf_dataset":self.a.hf_repo,
            "note":"offline W&B requires later wandb sync; local ZIP HF shards do not imply remote upload"})
    def ensure_test(self):
        if not self.result.exists():return
        obj=json.loads(self.result.read_text())
        ev=obj.get("heldout_evaluation")
        if not ev:return
        record={"vector_step":int(obj["world_steps"]),
                "true_transition_count":int(obj["world_steps"])*self.a.envs,
                "training_episodes_completed":int(obj.get("training_episodes_completed",0)),
                "evaluation":ev,"stage":"final_heldout_test",
                "selection":obj.get("heldout_test_model_selection","unknown"),
                "selected_checkpoint":obj.get("heldout_test_checkpoint")}
        out=journal_path(self.result,"test")
        data=json.dumps(record,allow_nan=False,sort_keys=True)+"\n"
        if not out.exists():out.write_text(data)
        elif out.read_text()!=data:raise ValueError("Immutable test result mismatch")
    def sync_wandb(self):
        for stream in STREAMS:
            base=int(self.state["wandb_offset"][stream])
            rows,end,_=read_new(journal_path(self.result,stream),base)
            if not rows:continue
            if stream=="episodes":
                # Lossless raw records are archived to HF; avoid 20k W&B steps.
                # Validate every row before advancing the W&B offset.
                for row in rows:metrics(stream,row,self.a.envs)
                self.state["wandb_offset"][stream]=end
                atomic_json(self.state_path,self.state)
                continue
            for row in rows:
                m=metrics(stream,row,self.a.envs)
                stride=self.a.optimizer_scalar_stride if stream=="optimizer" else (
                    self.a.reward_scalar_stride if stream=="reward" else 1)
                if stream in ("reward","optimizer") and int(row["vector_step"])%stride:continue
                if self.wandb is not None:self.wandb.log(m)
            self.state["wandb_offset"][stream]=end
            atomic_json(self.state_path,self.state)
    def _sync_hf_pending(self):
        if self.hf_api is None:return
        for shard in self.state["shards"]:
            if shard.get("uploaded"):continue
            p=self.store/shard["name"]
            if digest(p.read_bytes()) != shard["sha256"]:raise IOError("Local HF shard SHA mismatch")
            try:
                resp=self.hf_api.upload_file(path_or_fileobj=str(p),repo_id=self.a.hf_repo,
                    repo_type="dataset",path_in_repo=shard["path"],
                    commit_message=self.label+" "+self.a.algorithm+" immutable "+shard["stream"]+" audit logs")
                shard["uploaded"]=True
                shard["commit"]=str(getattr(resp,"oid",""))
            except Exception as err:
                shard["last_error"]=type(err).__name__
                self.state["errors"].append({"stream":shard["stream"],"error_type":type(err).__name__})
                if self.a.strict_hf:raise
            atomic_json(self.state_path,self.state)
    def sync_hf(self,force=False):
        if not force and time.monotonic()-self.last_archive < self.a.archive_interval_sec:return
        for stream in STREAMS:
            start=int(self.state["hf_offset"][stream])
            rows,end,raw=read_new(journal_path(self.result,stream),start)
            if not rows:continue
            for row in rows:metrics(stream,row,self.a.envs)
            data=archive(stream,raw,start,end,version=self.label)
            name=f"{stream}_{start:012d}_{end:012d}_{digest(data)[:12]}.zip"
            p=self.store/name
            if p.exists() and p.read_bytes()!=data:raise IOError("Archive checksum collision")
            if not p.exists():p.write_bytes(data)
            self.state["shards"].append({"stream":stream,"name":name,
                "sha256":digest(data),"raw_sha256":digest(raw),"uploaded":False,
                "path":f"runs/{self.a.run_id}/{self.label.lower()}/{self.a.algorithm}/seed-{self.a.seed}/logs/{name}"})
            self.state["hf_offset"][stream]=end
            atomic_json(self.state_path,self.state)
        self._sync_hf_pending()
        self.last_archive=time.monotonic()
    def upload_models(self):
        if self.hf_api is None or not self.result.exists():return
        r=json.loads(self.result.read_text())
        if r.get("status")!="V84_ROLLOUT_COMPLETED":return
        targets=[]
        for field,label in (("best_validation_checkpoint","best"),
                            ("saved_checkpoint","final")):
            p=Path(r.get(field) or "")
            if p.is_file():targets.append((p,label))
        for idx,pstr in enumerate(r.get("retained_validation_snapshots",[])):
            p=Path(pstr)
            if p.is_file():targets.append((p,"snapshot_"+str(idx)))
        for p,label in targets:
            sha=digest(p.read_bytes())
            if any(v["sha256"]==sha and v["label"]==label for v in self.state["model_uploads"]):continue
            dst=f"runs/{self.a.run_id}/{self.label.lower()}/{self.a.algorithm}/seed-{self.a.seed}/models/{label}_{sha[:12]}.pt"
            self.hf_api.upload_file(path_or_fileobj=str(p),repo_id=self.a.hf_repo,
                repo_type="dataset",path_in_repo=dst,
                commit_message=self.label+" "+self.a.algorithm+" model snapshot "+label)
            self.state["model_uploads"].append({"label":label,"sha256":sha,"remote_path":dst})
            atomic_json(self.state_path,self.state)
    def once(self,force=False):
        self.ensure_test();self.sync_wandb();self.sync_hf(force)
    def finish(self):
        self.once(force=True)
        if self.result.exists() and self.hf_api is not None and self.a.upload_models:
            self.upload_models()
        if self.wandb is not None:self.wandb.finish()
        atomic_json(self.store/"mirror_report.json",{"version":self.label,
            "wandb_mode":self.wandb_mode,"hf_mode":self.hf_mode,
            "shards":len(self.state["shards"]),
            "uploaded_shards":sum(int(x.get("uploaded",False)) for x in self.state["shards"]),
            "uploaded_models":len(self.state["model_uploads"]),
            "remote_upload_errors":self.state["errors"],
            "not_convergence_proof":True})
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--scenario-label",default="V151")
    p.add_argument("--scenario-path",type=Path,default=None)
    p.add_argument("--scenario-sha256",default=None)
    p.add_argument("--v147-inactive-agent-mask",action="store_true")
    p.add_argument("--v149-per-agent-alpha",action="store_true")
    p.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--train-episodes",type=int,default=20000)
    p.add_argument("--episode-steps",type=int,default=1000)
    p.add_argument("--validation-episodes",type=int,default=100)
    p.add_argument("--test-episodes",type=int,default=1000)
    p.add_argument("--envs",type=int,default=1024)
    p.add_argument("--batch-size",type=int,default=2048)
    p.add_argument("--replay-capacity",type=int,default=500000)
    p.add_argument("--wandb",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--wandb-entity",default="truongdaoanhduy-uit")
    p.add_argument("--wandb-project",default="uav_search_target")
    p.add_argument("--hf",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
    p.add_argument("--upload-models",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--strict-hf",action="store_true")
    p.add_argument("--follow",action="store_true")
    p.add_argument("--poll-sec",type=float,default=10)
    p.add_argument("--archive-interval-sec",type=float,default=600)
    p.add_argument("--optimizer-scalar-stride",type=int,default=10)
    p.add_argument("--reward-scalar-stride",type=int,default=10)
    a=p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]{6,64}",a.run_id):p.error("Invalid unique run ID")
    if min(a.poll_sec,a.optimizer_scalar_stride,a.reward_scalar_stride)<=0:p.error("Nonpositive stride")
    mirror=Mirror(a);mirror.connect()
    try:
        while True:
            done=False
            if a.result.exists():
                rec=json.loads(a.result.read_text())
                done=rec.get("status") not in ("RUNNING",None)
            mirror.once(force=done or not a.follow)
            if done or not a.follow:break
            time.sleep(a.poll_sec)
    finally:mirror.finish()
if __name__=="__main__":main()
