"""V176 W&B/HF live training + deferred Val100/Test1000 in ONE W&B run.

Do not mark run finished when the training JSON first appears: only the
supervisor-created complete.marker permits finalization after best-only test.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from scripts.gpu import v151_tracking as legacy
from scripts.gpu import v174_tracking as resources
from scripts.gpu import v184_wandb_metadata as tablemeta


def should_finish(result:Path,marker:Path)->bool:
    if not marker.is_file():
        return False
    if not result.is_file():
        raise RuntimeError("Deferred complete marker exists but result missing")
    data=json.loads(result.read_text())
    if (data.get("status")!="V84_ROLLOUT_COMPLETED"
        or data.get("deferred_evaluation",{}).get("status")!="COMPLETE"
        or int(data.get("heldout_evaluation",{}).get("completed_episodes",0))!=1000):
        raise RuntimeError("Refuse W&B finish before exact 1000 held-out test episodes")
    return True


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--complete-marker",type=Path,required=True)
    p.add_argument("--scenario-label",default="V157")
    p.add_argument("--scenario-path",type=Path,required=True)
    p.add_argument("--scenario-sha256",required=True)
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
    p.add_argument("--replay-backend",choices=("cpu_ram","disk_mmap","cuda_compact_fp16","cuda_compact_fp32"),default="cpu_ram")
    p.add_argument("--kaggle-account",default=None)
    p.add_argument("--kaggle-url",default=None)
    p.add_argument("--wandb",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--wandb-entity",default="truongdaoanhduy-uit")
    p.add_argument("--wandb-project",default="uav_search_target")
    p.add_argument("--hf",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
    p.add_argument("--upload-models",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--strict-hf",action="store_true")
    p.add_argument("--poll-sec",type=float,default=5)
    p.add_argument("--archive-interval-sec",type=float,default=600)
    p.add_argument("--optimizer-scalar-stride",type=int,default=10)
    p.add_argument("--reward-scalar-stride",type=int,default=10)
    a=p.parse_args(argv)
    # The original V176/V180 tracker expected the legacy 500k replay.
    # The V200 Kaggle 2xT4 FULL-FP32 experiment instead uses R=524288.
    # Keep the exact legacy contract; admit only the vetted new configuration.
    # Training must not be killed by a metadata-only parser mismatch.
    legacy_replay=(a.replay_capacity==500000 and a.replay_backend in
                   ("cpu_ram","disk_mmap","cuda_compact_fp16"))
    kaggle_fp32_replay=(a.replay_capacity==524288
                       and a.replay_backend=="cuda_compact_fp32"
                       and (a.envs,a.batch_size)==(1024,2048))
    if (a.validation_episodes!=100 or a.test_episodes!=1000
        or a.train_episodes!=20000
        or (a.envs,a.batch_size) not in ((1024,2048),(4096,8192))
        or not (legacy_replay or kaggle_fp32_replay)):
        p.error("V176/V180 legacy R500000 or V225 Kaggle FP32 E1024/B2048/R524288; Train20K/Val100/Test1000")
    try:
        tablemeta.kaggle_identity(a.kaggle_account,a.kaggle_url)
    except ValueError as exc:
        p.error(str(exc))
    a.follow=True
    return a


class ParameterMirror(resources.ResourceMirror):
    """Publish real torch counts once at run finalization, not per optimizer step."""

    def connect(self):
        super().connect()
        self._table_started_at=time.monotonic()
        self._table_last_bucket=None
        self._table_last_episodes=None
        if self.wandb is None:
            return
        metadata=tablemeta.kaggle_identity(
            getattr(self.a,"kaggle_account",None),getattr(self.a,"kaggle_url",None))
        metadata['runtime']={'algorithm':self.a.algorithm,'num_envs':self.a.envs,
                             'target_train_episodes':self.a.train_episodes}
        self.wandb.config.update(metadata)
        for key,value in metadata.items():
            if key!='runtime':self.wandb.summary[key]=value
        self.publish_table_metadata(force=True)

    def publish_table_metadata(self,force=False):
        if self.wandb is None:return
        seconds=max(0,time.monotonic()-self._table_started_at)
        count=tablemeta.completed_episodes(self.wandb.summary,self.a.train_episodes,
                                           envs=getattr(self.a,"envs",1))
        bucket=int(seconds//30)
        if force or count!=self._table_last_episodes:
            self.wandb.summary['Episodes']=f'{count} / {self.a.train_episodes}'
            self.wandb.summary['episodes_completed']=count
            self._table_last_episodes=count
        if force or bucket!=self._table_last_bucket:
            self.wandb.summary['Runtime']=tablemeta.runtime_label(seconds)
            self._table_last_bucket=bucket

    def publish_model_summary(self):
        if self.wandb is None:
            return
        sidecar=self.result.with_suffix(".model_params.json")
        if sidecar.is_file():
            counts=json.loads(sidecar.read_text())
        elif self.result.is_file():
            counts=json.loads(self.result.read_text()).get("model_parameter_summary")
        else:
            return
        if not isinstance(counts,dict) or counts.get("schema")!="V177_MODEL_PARAMETER_COUNTS":
            raise ValueError("Model parameter summary missing from real training result")
        if self.result.is_file():
            final=json.loads(self.result.read_text()).get("model_parameter_summary")
            if final is not None and final!=counts:
                raise ValueError("Model parameter sidecar and final result mismatch")
        if getattr(self,"_model_summary_published",False):
            return
        for name,val in counts.items():
            if name in ("schema","algorithm"):
                continue
            if not isinstance(val,int) or val<0:
                raise ValueError("Invalid model parameter value "+name)
            self.wandb.summary["model/"+name]=val
        self.wandb.summary["model/algorithm"]=counts["algorithm"]
        self._model_summary_published=True

    def once(self,force=False):
        super().once(force=force)
        self.publish_table_metadata(force=force)
        self.publish_model_summary()

    def _sync_hf_pending(self):
        # A transient HF outage must NOT kill expensive Training20k. Persist
        # the failed shard in local ZIP + state and retry on the next poll.
        # The FINAL assert_complete_delivery() remains fail-closed.
        original=self.a.strict_hf
        try:
            self.a.strict_hf=False
            return super()._sync_hf_pending()
        finally:
            self.a.strict_hf=original

    def _sync_checkpoint_snapshots(self):
        # The Val100 actor bank may contain ~200 checkpoints.  A transient
        # network error is retained and retried instead of aborting Test1000.
        # Hash/manifest errors must remain fatal (RuntimeError).
        try:
            return super()._sync_checkpoint_snapshots()
        except (ConnectionError,TimeoutError) as exc:
            self.state["errors"].append({
                "stream":"validation_model_snapshots",
                "error_type":type(exc).__name__})
            legacy.atomic_json(self.state_path,self.state)

    def assert_complete_delivery(self):
        """On authenticated HF, NEVER report success with pending ZIP shards."""
        if self.hf_api is None:
            # Missing credentials in explicit offline mode is local-only, not
            # a claim that a remote upload happened.
            return
        shards=self.state.get("shards",[])
        pending=[row.get("name",row.get("stream","unknown")) for row in shards
                 if not row.get("uploaded")]
        if pending:
            raise RuntimeError(
                f"Hugging Face upload incomplete: {len(pending)} pending shards; "
                f"first={pending[0]}")
        if getattr(self.a,"upload_models",False) and self.result.is_file():
            obj=json.loads(self.result.read_text())
            if obj.get("deferred_evaluation",{}).get("status")=="COMPLETE":
                labels={r.get("label") for r in self.state.get("model_uploads",[])}
                missing=[
                    name for field,name in (
                        ("best_validation_checkpoint","best"),
                        ("saved_checkpoint","final")
                    ) if obj.get(field) and name not in labels]
                if missing:
                    raise RuntimeError("Hugging Face model upload incomplete: "+",".join(missing))
                # Deferred validation is post-training; every immutable Actor
                # snapshot in the paired validation journal must be archived.
                archive=legacy.journal_path(self.result,"validation")
                if not archive.is_file():
                    raise RuntimeError("Hugging Face validation checkpoint journal missing")
                uploaded={r.get("label"):r.get("sha256")
                          for r in self.state.get("model_uploads",[])}
                for rowtext in archive.read_text().splitlines():
                    if not rowtext.strip():
                        continue
                    row=json.loads(rowtext)
                    actor=row.get("model_snapshot_path")
                    if not actor:
                        raise RuntimeError("Missing immutable validation Actor artifact")
                    label="step"+str(int(row["vector_step"])).zfill(8)
                    if uploaded.get(label)!=row.get("model_snapshot_sha256"):
                        raise RuntimeError("Hugging Face validation Actor upload incomplete: "+label)

    def finish(self):
        self.publish_model_summary()
        super().finish()
        self.assert_complete_delivery()


def main(argv=None)->int:
    a=parse_args(argv)
    # V174 extension uses legacy STREAMS and metrics. Only patch the
    # subprocess-local module, not shared files or import-time global state.
    legacy.STREAMS=resources.STREAMS
    legacy.metrics=resources.metrics
    mirror=ParameterMirror(a)
    mirror.connect()
    try:
        while True:
            complete=should_finish(a.result,a.complete_marker)
            mirror.once(force=complete)
            if complete:break
            time.sleep(a.poll_sec)
    finally:
        mirror.finish()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
