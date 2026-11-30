"""V174 opt-in W&B/HF observability wrapper; V151 tracker stays byte-identical.

Adds a periodic resource JSONL stream to W&B and HF and uploads immutable
validation model snapshots incrementally when the HF dataset is connected.
"""
from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path

from scripts.gpu import v151_tracking as legacy

_ORIGINAL_METRICS=legacy.metrics
STREAMS=(*legacy.STREAMS,"resources")


def metrics(stream,row,envs):
    if stream!="resources":
        return _ORIGINAL_METRICS(stream,row,envs)
    step=int(row["vector_step"])
    count=int(row["true_transition_count"])
    if step<0 or count!=step*int(envs):
        raise ValueError("Resource time axis does not match training transitions")
    result={"time/true_transitions":count,"time/vector_step":step}
    def add(prefix,section,mapping):
        for source,key in mapping.items():
            val=legacy.value(section.get(source))
            if val is not None:result[prefix+key]=val
    add("resources/host/",row.get("host",{}),{
        "cpu_pct":"cpu_util_pct",
        "ram_used_mib":"ram_used_mib",
        "ram_peak_observed_mib":"ram_peak_observed_mib",
        "ram_total_mib":"ram_total_mib",
    })
    add("resources/process/",row.get("process",{}),{
        "cpu_pct_one_core_100":"cpu_pct_one_core_100",
        "rss_mib":"rss_mib",
        "peak_rss_mib":"peak_rss_mib",
    })
    for g in row.get("gpu",[]):
        i=int(g["index"])
        if not 0<=i<256:
            raise ValueError("GPU index out of range")
        add(f"resources/gpu_{i}/",g,{
            "memory_used_mib":"vram_used_mib",
            "vram_peak_observed_mib":"vram_peak_observed_mib",
            "memory_total_mib":"vram_total_mib",
            "utilization_pct":"utilization_pct",
        })
    return result


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


class ResourceMirror(legacy.Mirror):
    def connect(self):
        super().connect()
        if self.wandb is not None:
            self.wandb.define_metric("resources/*",step_metric="time/true_transitions")

    def _sync_checkpoint_snapshots(self):
        if self.hf_api is None or not self.a.upload_models:
            return
        path=legacy.journal_path(self.result,"validation")
        if not path.exists():
            return
        uploaded={r["label"] for r in self.state["model_uploads"]}
        with path.open("r",encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():continue
                row=json.loads(line)
                filepath=row.get("model_snapshot_path")
                if not filepath:
                    continue
                checkpoint=Path(filepath)
                label="step"+str(int(row["vector_step"])).zfill(8)
                if label in uploaded or not checkpoint.is_file():
                    continue
                sha=sha_file(checkpoint)
                if sha!=row.get("model_snapshot_sha256"):
                    raise RuntimeError("Validation snapshot mutated after evaluation")
                remote=(f"runs/{self.a.run_id}/{self.label.lower()}/"
                        f"{self.a.algorithm}/seed-{self.a.seed}/models/"
                        f"{label}_{sha[:12]}.pt")
                self.hf_api.upload_file(path_or_fileobj=str(checkpoint),
                    repo_id=self.a.hf_repo,repo_type="dataset",path_in_repo=remote,
                    commit_message=f"{self.label} immutable model {label}")
                self.state["model_uploads"].append(dict(
                    label=label,sha256=sha,remote_path=remote))
                uploaded.add(label)
                legacy.atomic_json(self.state_path,self.state)

    def once(self,force=False):
        super().once(force=force)
        self._sync_checkpoint_snapshots()

    def finish(self):
        # The training child can write result.json before the supervising parent
        # flushes the final resource sample. Wait for the summary marker before
        # the final W&B/HF sync, preventing an incomplete last resource shard.
        if getattr(self.a,"follow",False):
            marker=self.result.with_suffix(".resource_summary.json")
            for _ in range(20):
                if marker.is_file():
                    break
                time.sleep(1)
        super().finish()

    def upload_models(self):
        if self.hf_api is None or not self.result.exists():
            return
        run=json.loads(self.result.read_text())
        if run.get("status")!="V84_ROLLOUT_COMPLETED":
            return
        known={x["label"] for x in self.state["model_uploads"]}
        for field,label in (("best_validation_checkpoint","best"),
                            ("saved_checkpoint","final")):
            path=Path(run.get(field) or "")
            if label in known or not path.is_file():
                continue
            sha=sha_file(path)
            remote=(f"runs/{self.a.run_id}/{self.label.lower()}/"
                f"{self.a.algorithm}/seed-{self.a.seed}/models/"
                f"{label}_{sha[:12]}.pt")
            self.hf_api.upload_file(path_or_fileobj=str(path),repo_id=self.a.hf_repo,
                repo_type="dataset",path_in_repo=remote,
                commit_message=f"{self.label} canonical {label} model")
            self.state["model_uploads"].append(dict(label=label,
                                     sha256=sha,remote_path=remote))
            legacy.atomic_json(self.state_path,self.state)


# The legacy main() accesses module globals. Override ONLY for the V174 CLI
# subprocess, not at import time: other tests and V151/V157 runs remain intact.
if __name__=="__main__":
    legacy.STREAMS=STREAMS
    legacy.metrics=metrics
    legacy.Mirror=ResourceMirror
    legacy.main()
