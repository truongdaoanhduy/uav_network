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
    if (a.validation_episodes!=100 or a.test_episodes!=1000
        or a.train_episodes!=20000 or a.envs!=1024
        or a.batch_size!=2048 or a.replay_capacity!=500000):
        p.error("V176 frozen Train20000/E1024/B2048/Val100/Test1000 contract")
    a.follow=True
    return a


class ParameterMirror(resources.ResourceMirror):
    """Publish real torch counts once at run finalization, not per optimizer step."""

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
        self.publish_model_summary()

    def finish(self):
        self.publish_model_summary()
        super().finish()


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
