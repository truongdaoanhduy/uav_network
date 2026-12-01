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
STREAMS=(*legacy.STREAMS,"resources","episodes","episode_windows","dual_gpu_pool")


def metrics(stream,row,envs):
    if stream=="dual_gpu_pool":
        from scripts.gpu.v190_episode_observability import METRICS
        if (row.get("source")!="V193_DUAL_GPU_UNPAIRED" or
            row.get("comparison_paired") is not False or
            row.get("eligible_for_best_selection") is not False or
            int(row["expected_episodes"])!=100 or int(row["actual_episodes"])!=100 or
            not 1<=int(row["checkpoint_index"]) or
            int(row["gpu"]) not in (0,1)):
            raise ValueError("Unpaired dual GPU checkpoint cohort invalid")
        result={"time/eval_checkpoint_index":int(row["checkpoint_index"]),
                "diagnostic/unpaired_pool/gpu_index":int(row["gpu"]),
                "diagnostic/unpaired_pool/episode_count":100}
        for key,stats in row["metric_summary"].items():
            if key not in METRICS or int(stats.get("count",-1))!=100:
                raise ValueError("Invalid dual GPU pool metric: "+key)
            for kind in ("mean","std"):
                value=legacy.value(stats.get(kind))
                if value is None or (kind=="std" and value<0):
                    raise ValueError("Nonfinite dual GPU pool summary: "+key)
                result[f"diagnostic/unpaired_pool/{key}_{kind}"]=value
        return result
    if stream=="episodes":
        from scripts.gpu.v190_episode_observability import METRICS
        if row.get("schema")!="V190_COMPLETED_EPISODE_V1":raise ValueError("Wrong raw episode schema")
        if int(row["true_transition_count"])!=int(row["vector_step"])*int(envs):
            raise ValueError("Raw episode transition axis mismatch")
        if int(row["episode_index"])<1 or not 0<=int(row["env_id"])<int(envs):
            raise ValueError("Invalid raw episode index/env_id")
        for k in METRICS:
            if k in row and legacy.value(row[k]) is None:raise ValueError("Nonfinite raw metric "+k)
        return {} # raw JSONL is for lossless HF archives, NOT W&B
    if stream=="episode_windows":
        from scripts.gpu.v190_episode_observability import METRICS
        w=int(row["window"])
        if row.get("schema")!="V190_EPISODE_WINDOW_V1" or w<1 or w>100000:
            raise ValueError("Invalid V190 window schema")
        if int(row["true_transition_count"])!=int(row["vector_step"])*int(envs):
            raise ValueError("Window transition axis mismatch")
        if (not 1<=int(row["count"])<=w or int(row["episode_end"])-int(row["episode_start"])+1!=int(row["count"])):
            raise ValueError("Invalid window episode span")
        result={"time/train_episodes":int(row["episode_end"]),
                "time/true_transitions":int(row["true_transition_count"]),
                "time/vector_step":int(row["vector_step"])}
        prefix=f"train/window{w}/"
        result[prefix+"episode_count"]=int(row["count"])
        for key,stats in row["metrics"].items():
            if key not in METRICS:raise ValueError("Unknown episode window metric "+key)
            for stat in ("mean","std"):
                value=legacy.value(stats.get(stat))
                if value is None or (stat=="std" and value<0):
                    raise ValueError("Invalid window statistic "+key+"/"+stat)
                result[prefix+key+"_"+stat]=value
        return result
    if stream!="resources":
        result=_ORIGINAL_METRICS(stream,row,envs)
        if stream=="progress" and row.get("training_episodes_completed") is not None:
            n=int(row["training_episodes_completed"])
            if n<0:
                raise ValueError("Negative completed-training-episode count")
            result["time/train_episodes"]=n
        if stream=="progress":
            battery=legacy.value(row.get("train_episode_battery_pct_mean"))
            if battery is not None:
                if not 0<=battery<=100:
                    raise ValueError("Invalid completed-episode battery percent")
                result["train/battery_end_pct_mean"]=battery
        if stream=="progress":
            for source,target in (
                ("train_episode_team_coverage_legal_pct_mean","train/team_coverage_legal_pct_mean"),
                ("train_episode_gcs_delivered_coverage_pct_mean","train/gcs_delivered_coverage_pct_mean"),
                ("train_episode_gcs_delivered_coverage_legal_pct_mean","train/gcs_delivered_coverage_legal_pct_mean"),
                ("train_episode_false_confirmed_cells_mean","train/false_confirmed_cells_mean"),
                ("train_episode_full15_success_mean","train/full15_success_rate"),
                ("train_episode_safety_failed_mean","train/safety_failed_rate"),
                ("train_episode_local_targets_found_mean","train/local_targets_found_mean"),
                ("train_episode_local_target_discovery_pct_mean","train/local_target_discovery_pct_mean"),
                ("train_episode_ds_uav_ignorance_legal_mean","train/ds_uav_ignorance_legal_mean"),
                ("train_episode_ds_gcs_ignorance_legal_mean","train/ds_gcs_ignorance_legal_mean"),
            ):
                point=legacy.value(row.get(source))
                if point is not None:
                    if (source.endswith("_pct_mean") and not 0<=point<=100) or (
                        source in ("train_episode_full15_success_mean",
                                   "train_episode_safety_failed_mean") and not 0<=point<=1) or (
                        source.startswith("train_episode_ds_") and not 0<=point<=1) or (
                        source=="train_episode_local_targets_found_mean" and not 0<=point<=15):
                        raise ValueError("Invalid completed episode metric "+source)
                    result[target]=point
        return result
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
            self.wandb.define_metric("time/train_episodes")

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

    def publish_peak_summary(self):
        """Persist run-wide MAX values, not just the latest resource sample.

        ResourceSampler.close() writes one monotonically accumulated summary.
        A run without resource samples must NOT invent zero-usage peaks.
        """
        marker=self.result.with_suffix(".resource_summary.json")
        if self.wandb is None or not marker.is_file():
            return
        peak=json.loads(marker.read_text())
        if not isinstance(peak.get("gpu_peak_observed_mib"),dict):
            raise ValueError("Missing all-GPU peak resource dictionary")
        for index,v in peak["gpu_peak_observed_mib"].items():
            i=int(index)
            if i<0 or i>255 or str(i)!=index:
                raise ValueError("Invalid peak GPU index")
            peak_mib=float(v)
            if not 0<=peak_mib<float("inf"):
                raise ValueError("Invalid GPU VRAM max")
            self.wandb.summary[f"resources/gpu_{i}/vram_peak_observed_mib"]=peak_mib
        for src,dest in (
            ("process_rss_peak_mib","resources/process/peak_rss_mib"),
            ("host_ram_peak_observed_mib","resources/host/ram_peak_observed_mib"),
        ):
            v=float(peak[src])
            if not 0<=v<float("inf"):
                raise ValueError("Invalid summary peak "+src)
            self.wandb.summary[dest]=v
        self.wandb.summary["resources/sample_count"]=int(peak["samples"])
        self.wandb.summary["resources/gpu_poll_errors"]=int(peak["gpu_poll_errors"])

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
        self.publish_peak_summary()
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
