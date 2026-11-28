#!/usr/bin/env python3
"""V138 independent observer for canonical Phase2 JSONL logs.

Online W&B gets lightweight scalars; Hugging Face gets immutable gzip parts
of original structured diagnostics. W&B and HF writes are opt-in. The
source runner and its MATD3/MASAC algorithms remain unchanged.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

METRICS=("return","gcs_delivery_pct","team_coverage_pct","false_confirmed_cells",
         "battery_pct","full15_success","safety_failed","length")
SENSITIVE=re.compile(r"api[_-]?key|password|secret|access[_-]?token|private[_-]?key|credentials",re.I)
TOKEN_TEXT=re.compile(r"hf_[A-Za-z0-9]{24,}")
IDENTITY=re.compile(r"^[A-Za-z0-9_-]{5,64}$")
REPO=re.compile(r"^[\w.-]+/[\w.-]+$")

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def ensure_safe_record(value):
    if not isinstance(value,dict):raise ValueError("log record must be an object")
    def walk(item):
        if isinstance(item,dict):
            for key,val in item.items():
                if SENSITIVE.search(str(key)):raise ValueError("blocked secret field in public forensic record")
                walk(val)
        elif isinstance(item,list):
            for element in item:walk(element)
        elif isinstance(item,str):
            if TOKEN_TEXT.search(item):raise ValueError("blocked possible HF access token in log")
    walk(value)
    return value

def finite(v,key):
    if isinstance(v,bool) or not isinstance(v,(int,float)):raise ValueError("not numerical: "+key)
    f=float(v)
    if not math.isfinite(f):raise ValueError("not finite: "+key)
    return f

def progression(row,envs):
    step=int(row["vector_step"]);x=int(row["true_transition_count"])
    if x!=step*envs or x<1:raise ValueError("progress transition axis mismatch")
    metric={"train/env_transitions":x,"train/vector_step":step}
    for src,dst in (("mean_reward","reward_per_step"),("training_reward_mean","training_reward_mean"),
                    ("shield_cost_mean","shield_cost"),("episodes_ended","episodes_ended_window"),
                    ("cumulative_episode_count","episodes_completed")):
        if src in row:metric["train/"+dst]=finite(row[src],src)
    for src,prefix in (("termination_reason_counts","term"),
                       ("safety_failure_type_counts","safety")):
        for k,v in row.get(src,{}).items():
            if re.fullmatch("[A-Za-z0-9_]+",k):metric["train/"+prefix+"/"+k]=finite(v,k)
    ups=row.get("updates",[])
    if ups:
        keys=set.intersection(*(set(item) for item in ups))
        for k in sorted(keys):
            if re.fullmatch("[A-Za-z0-9_./-]+",k) and all(isinstance(o[k],(int,float)) for o in ups):
                metric["optimizer/"+k.replace(".","_")]=sum(finite(o[k],k) for o in ups)/len(ups)
        metric["train/optimizer_records_this_log"]=len(ups)
    return metric

def validation(row,envs):
    step=int(row["vector_step"]);x=int(row.get("true_transition_count",step*envs))
    if x!=step*envs or x<1:raise ValueError("evaluation transition axis mismatch")
    eva=row["evaluation"]
    if eva.get("deterministic") is not True or int(eva.get("completed_episodes",0))<1:
        raise ValueError("validation must be deterministic with completed episodes")
    metric={"eval/env_transitions":x,"eval/vector_step":step,
            "eval/episodes":int(eva["completed_episodes"]),"eval/eval_seed":int(eva["eval_seed"])}
    for name in METRICS:
        if name in eva.get("metrics",{}):
            metric["eval/"+name]=finite(eva["metrics"][name]["mean"],name)
    return metric

class JSONLTail:
    def __init__(self,path):self.path=Path(path);self.offset=0;self.remainder=b""
    def read(self):
        if not self.path.is_file():return []
        n=self.path.stat().st_size
        if n<self.offset:raise IOError("source append-only JSONL was truncated")
        with self.path.open("rb") as f:
            f.seek(self.offset);part=f.read()
        self.offset+=len(part)
        data=self.remainder+part
        chunks=data.split(b"\n")
        self.remainder=chunks.pop()
        return [chunk.decode("utf-8") for chunk in chunks if chunk.strip()]

class WandbSink:
    def __init__(self,mode,meta,path,entity,project,run_id,client=None):
        self.mode=mode;self.run=client
        if mode not in ("disabled","offline","online"):raise ValueError("W&B mode")
        if mode=="online" and not os.getenv("WANDB_API_KEY") and client is None:
            raise RuntimeError("WANDB_API_KEY missing on GPU host; online mode not started")
        if mode=="disabled":return
        if self.run is None:
            import wandb
            Path(path).mkdir(parents=True,exist_ok=True)
            self.run=wandb.init(entity=entity or None,project=project,
                id=run_id,name=f"V138-{meta['algorithm'].upper()}-{meta['profile']}-S{meta['seed']}",
                group=f"V138-{meta['profile']}-{meta['algorithm']}",
                mode=mode,resume="allow",dir=str(path),config=meta,
                settings=wandb.Settings(init_timeout=40,console="off"))
        for prefix in ("train","eval"):
            axis=prefix+"/env_transitions"
            self.run.define_metric(axis)
            self.run.define_metric(prefix+"/*",step_metric=axis,step_sync=False)
        self.run.define_metric("optimizer/*",step_metric="train/env_transitions",step_sync=False)
    def log(self,data):
        if self.run:self.run.log(data)
    def finish(self):
        if self.run:self.run.finish()
    @property
    def url(self):return getattr(self.run,"url",None)

class HFArchive:
    def __init__(self,mode,folder,repo_id,prefix,chunk_records=120,private=False,client=None,verify=True):
        if mode not in ("disabled","local","upload"):raise ValueError("HF mode")
        if not REPO.fullmatch(repo_id):raise ValueError("bad repo id")
        if not prefix.startswith("runs/") or ".." in prefix.split("/"):
            raise ValueError("unsafe remote folder")
        if mode=="upload" and not os.getenv("HF_TOKEN") and client is None:
            raise RuntimeError("HF_TOKEN missing on GPU host; upload mode not started")
        self.mode=mode;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.repo_id=repo_id;self.prefix=prefix;self.private=bool(private)
        self.chunk_records=int(chunk_records);self.client=client;self.verify=bool(verify)
        self.buffers=defaultdict(list);self.parts=[];self.errors=[]
        if self.chunk_records<1:raise ValueError("invalid chunk size")
    def append(self,kind,raw):
        if kind not in ("train","eval","optimizer","reward"):raise ValueError("kind")
        item=ensure_safe_record(json.loads(raw))
        if self.mode=="disabled":return
        self.buffers[kind].append(json.dumps(item,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
        threshold=max(self.chunk_records,2000) if kind in ("optimizer","reward") else self.chunk_records
        if len(self.buffers[kind])>=threshold:self.flush(kind)
    def _remote(self,part,path):
        try:
            if self.client is None:
                from huggingface_hub import HfApi
                self.client=HfApi(token=os.environ["HF_TOKEN"])
            info=self.client.repo_info(repo_id=self.repo_id,repo_type="dataset")
            if bool(info.private)!=self.private:raise RuntimeError("HF repo visibility mismatch")
            commit=self.client.upload_file(path_or_fileobj=str(path),
                path_in_repo=part["remote_path"],repo_id=self.repo_id,repo_type="dataset",
                commit_message="V138 immutable diagnostic chunk "+path.name)
            if self.verify:
                from huggingface_hub import hf_hub_download
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as tmp:
                    other=hf_hub_download(repo_id=self.repo_id,repo_type="dataset",
                       filename=part["remote_path"],revision=commit.oid,
                       token=os.environ.get("HF_TOKEN"),local_dir=tmp,force_download=True)
                    if digest(other)!=part["sha256"]:raise IOError("HF readback checksum mismatch")
            part["hf_uploaded"]=True
            part["hf_revision"]=commit.oid
        except Exception as e:
            self.errors.append({"part":path.name,"error_type":type(e).__name__})
    def flush(self,kind):
        records=self.buffers[kind]
        if self.mode=="disabled" or not records:return
        index=1+sum(p["kind"]==kind for p in self.parts)
        name=f"{kind}-{index:06d}.jsonl.gz"
        path=self.folder/name
        if path.exists():raise FileExistsError("immutable chunk already exists")
        path.write_bytes(gzip.compress("".join(records).encode(),mtime=0))
        part={"kind":kind,"name":name,"records":len(records),
              "bytes":path.stat().st_size,"sha256":digest(path),
              "remote_path":self.prefix+"/logs/"+name,"hf_uploaded":False}
        self.parts.append(part);self.buffers[kind]=[]
        if self.mode=="upload":self._remote(part,path)
        self.index()
    def index(self):
        info={"schema":"V138_HF_LOG_INDEX","repo_id":self.repo_id,"prefix":self.prefix,
              "mode":self.mode,"parts":self.parts,"errors":self.errors}
        (self.folder/"HF_LOG_INDEX.json").write_text(json.dumps(info,indent=2)+"\n")
    def finish(self):
        for kind in list(self.buffers):self.flush(kind)
        self.index()
    @property
    def url(self):return f"https://huggingface.co/datasets/{self.repo_id}/tree/main/{self.prefix}"

class Observer:
    def __init__(self,path,*,algorithm,profile,seed,envs,run_id,spool,
                 wandb_mode="disabled",hf_mode="local",hf_repo="duy95/uav-search-diagnostics",
                 wandb_entity="",wandb_project="uav_search_target",chunk_records=120,
                 wb_client=None,hf_client=None):
        if algorithm not in ("matd3","masac") or profile not in ("v103","v105") or envs<1:
            raise ValueError("invalid run config")
        if not IDENTITY.fullmatch(run_id):raise ValueError("bad run id")
        self.path=Path(path);self.meta=dict(algorithm=algorithm,profile=profile,
            seed=seed,envs=envs,run_id=run_id,phase="canonical_DS_only",power_w=0.1)
        self.spool=Path(spool);self.spool.mkdir(parents=True,exist_ok=True)
        self.wb=WandbSink(wandb_mode,self.meta,self.spool/"wandb",wandb_entity,
                          wandb_project,run_id,client=wb_client)
        self.hf=HFArchive(hf_mode,self.spool/"hf_archives",hf_repo,
                          f"runs/{run_id}/phase2/{profile}/{algorithm}/seed-{seed}",
                          chunk_records=chunk_records,client=hf_client)
        self.tails={"train":JSONLTail(self.path.with_suffix(".progress.jsonl")),
                    "eval":JSONLTail(self.path.with_suffix(".validation.jsonl")),
                    "optimizer":JSONLTail(self.path.with_suffix(".optimizer.jsonl")),
                    "reward":JSONLTail(self.path.with_suffix(".reward.jsonl"))}
        self.last_x={"train":0,"eval":0,"optimizer":0,"reward":0}
        self.count={"train":0,"eval":0,"optimizer":0,"reward":0}
    def poll(self):
        for kind,reader in self.tails.items():
            for line in reader.read():
                record=json.loads(line)
                if kind=="reward":
                    step=int(record["vector_step"])
                    if int(record["true_transition_count"])!=step*self.meta["envs"] or step<=self.last_x[kind]:
                        raise ValueError("bad full per-step reward trace order")
                    for v in ("reward_sum","reward_sum_sq","reward_mean","reward_std"):
                        finite(record[v],v)
                    self.last_x[kind]=step
                elif kind=="optimizer":
                    step=int(record["vector_step"]);u=int(record["optimizer_step"])
                    if int(record["true_transition_count"])!=step*self.meta["envs"] or u<=self.last_x[kind]:
                        raise ValueError("bad optimizer trace transition/update order")
                    if not all(math.isfinite(finite(v,k)) for k,v in record["metrics"].items()):
                        raise ValueError("bad optimizer metric")
                    self.last_x[kind]=u
                else:
                    stats=progression(record,self.meta["envs"]) if kind=="train" else validation(record,self.meta["envs"])
                    x=stats[kind+"/env_transitions"]
                    if x<=self.last_x[kind]:raise ValueError("non-monotonic duplicate training/eval x")
                    self.last_x[kind]=x
                    self.wb.log(stats)
                self.hf.append(kind,line)
                self.count[kind]+=1
        return sum(self.count.values())
    def finish(self):
        self.poll();self.hf.finish()
        status=None;result_sha=None
        if self.path.exists():
            result=json.loads(self.path.read_text())
            if result.get("algorithm")!=self.meta["algorithm"] or int(result.get("envs",-1))!=self.meta["envs"]:
                raise ValueError("runner identity mismatch")
            status=result.get("status");result_sha=digest(self.path)
        payload={"schema":"V138_OBSERVER_SUMMARY","source_result":str(self.path),
                 "result_sha256":result_sha,"training_status":status,
                 "meta":self.meta,"event_counts":self.count,"last_x":self.last_x,
                 "wandb_mode":self.wb.mode,"wandb_url":self.wb.url,
                 "hf_mode":self.hf.mode,"hf_url":self.hf.url,
                 "hf_archive_part_count":len(self.hf.parts),
                 "hf_uploaded_parts":sum(p["hf_uploaded"] for p in self.hf.parts),
                 "hf_upload_error_types":self.hf.errors}
        (self.spool/"V138_OBSERVER_SUMMARY.json").write_text(json.dumps(payload,indent=2)+"\n")
        self.wb.finish()
        return payload

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-json",type=Path,required=True)
    p.add_argument("--algorithm",choices=["matd3","masac"],required=True)
    p.add_argument("--profile",choices=["v103","v105"],required=True)
    p.add_argument("--envs",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--spool",type=Path,required=True)
    p.add_argument("--wandb-mode",choices=["disabled","offline","online"],default="disabled")
    p.add_argument("--wandb-entity",default=os.getenv("WANDB_ENTITY",""))
    p.add_argument("--wandb-project",default=os.getenv("WANDB_PROJECT","uav_search_target"))
    p.add_argument("--hf-mode",choices=["disabled","local","upload"],default="local")
    p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
    p.add_argument("--hf-chunk-records",type=int,default=120)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--poll-seconds",type=float,default=5.0)
    p.add_argument("--max-idle-seconds",type=int,default=1800)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    obs=Observer(args.run_json,algorithm=args.algorithm,profile=args.profile,seed=args.seed,
       envs=args.envs,run_id=args.run_id,spool=args.spool,
       wandb_mode=args.wandb_mode,wandb_entity=args.wandb_entity,wandb_project=args.wandb_project,
       hf_mode=args.hf_mode,hf_repo=args.hf_repo,chunk_records=args.hf_chunk_records)
    last=0;changed=time.monotonic()
    while True:
        n=obs.poll()
        if n!=last:last=n;changed=time.monotonic()
        if not args.watch:break
        if args.run_json.exists() and json.loads(args.run_json.read_text()).get("status") not in ("RUNNING",None):
            break
        if time.monotonic()-changed>args.max_idle_seconds:
            raise TimeoutError("monitor idle timeout; source logs safe on disk")
        time.sleep(max(.2,args.poll_seconds))
    result=obs.finish()
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result["training_status"] not in ("FAIL","ERROR") else 1

if __name__=="__main__":raise SystemExit(main())
