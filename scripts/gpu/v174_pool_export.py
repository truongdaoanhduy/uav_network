"""Export completed grouped Warp checkpoint diagnostics to W&B and HF.

The cohorts are UNPAIRED (distinct world lane IDs); graphs describe samples
per checkpoint but must NOT select a winning checkpoint. Standard fixed-seed
validation chooses best and final held-out tests best only.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile


def flatten_group(group,split):
    if not 0<group["completed_episodes"]<=group["expected_episodes"]:
        raise ValueError("No completed checkpoint evaluation episodes")
    metrics=group["metric_summary"]
    row={"checkpoint/index":int(group["checkpoint_index"]),
         "checkpoint/num_episodes":int(group["completed_episodes"])}
    mapping={
      "return":"return",
      "gcs_delivery_pct":"delivery_pct",
      "team_coverage_pct":"coverage_pct",
      "team_coverage_legal_pct":"coverage_legal_pct",
      "gcs_delivered_coverage_pct":"gcs_delivered_coverage_pct",
      "full15_success":"full15_success_rate",
      "false_confirmed_cells":"false_confirmed_cells",
      "safety_failed":"safety_failure_rate",
      "battery_pct":"battery_pct",
      "length":"episode_length"}
    for source,name in mapping.items():
        for statistic in ("mean","iqm","std"):
            number=metrics[source][statistic]
            row[f"checkpoint/{name}/{statistic}"]=float(number)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--offline-ok",action="store_true")
    p.add_argument("--no-wandb",action="store_true")
    p.add_argument("--no-hf",action="store_true")
    p.add_argument("--wandb-entity",default="truongdaoanhduy-uit")
    p.add_argument("--wandb-project",default="uav_search_target")
    p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
    args=p.parse_args()
    raw=args.input.read_bytes()
    result=json.loads(raw)
    if result.get("status")!="COMPLETE":
        p.error("Cannot publish incomplete or failed checkpoint diagnostics")
    if not result["waves"] or not all(x["status"]=="COMPLETE" for x in result["waves"]):
        p.error("Incomplete checkpoint waves")
    if not args.offline_ok and not args.no_wandb and not os.getenv("WANDB_API_KEY"):
        p.error("No WANDB_API_KEY: use --offline-ok to retain offline charts")
    if not args.offline_ok and not args.no_hf and not os.getenv("HF_TOKEN"):
        p.error("No HF_TOKEN: use --offline-ok to save an archival ZIP locally")
    rows=[flatten_group(g,result["split"]) for wave in result["waves"] for g in wave["groups"]]
    run_hash=hashlib.sha256(raw).hexdigest()
    out=args.input.with_suffix(".checkpoint_metrics.jsonl")
    if out.exists():
        p.error("Do not overwrite existing checkpoint metrics")
    out.write_text("".join(json.dumps(row,sort_keys=True)+"\n" for row in rows))
    meta=dict(checkpoint_count=len(rows),algorithm=result["algorithm"],
        split=result["split"],paired=False,valid_for_best_selection=False,
        num_episodes=sum(row["checkpoint/num_episodes"] for row in rows),
        sha256_raw=run_hash)
    raw_meta=json.dumps(meta,indent=2,sort_keys=True).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr("checkpoint_pool.json",raw)
        z.writestr("checkpoint_metrics.jsonl",out.read_bytes())
        z.writestr("summary.json",raw_meta)
        resource=args.input.with_suffix(".resource_summary.json")
        if resource.exists():z.writestr("resource_summary.json",resource.read_bytes())
        resource_trace=args.input.with_suffix(".resources.jsonl")
        if resource_trace.exists():z.writestr("resources.jsonl",resource_trace.read_bytes())
    archive=args.input.with_suffix(".checkpoint_hf_shard.zip")
    archive.write_bytes(buf.getvalue())
    mode="disabled"
    if not args.no_wandb:
        import wandb
        mode="online" if os.getenv("WANDB_API_KEY") else "offline"
        run=wandb.init(entity=args.wandb_entity,project=args.wandb_project,
            id="v174pool"+run_hash[:16],resume="allow",mode=mode,
            name=f"V174-UNPAIRED-{result['algorithm']}-{result['split']}-CP{len(rows)}",
            group=f"V174-UNPAIRED-{result['algorithm']}",
            tags=["V174","checkpoint_pool","unpaired","NOT_FOR_BEST_SELECTION"],
            dir=str(args.input.parent),
            config=meta,save_code=False)
        run.define_metric("checkpoint/index")
        run.define_metric("checkpoint/*",step_metric="checkpoint/index")
        for row in rows:
            run.log(row)
        # Show VRAM and CPU/RAM as time-series, not just end-of-run peaks.
        resource_file=args.input.with_suffix(".resources.jsonl")
        if resource_file.exists():
            run.define_metric("eval_resources/elapsed_sec")
            run.define_metric("eval_resources/*",step_metric="eval_resources/elapsed_sec")
            start=None
            with resource_file.open("r",encoding="utf-8") as fp:
                for line in fp:
                    if not line.strip():continue
                    sample=json.loads(line)
                    now=float(sample["timestamp_unix_s"])
                    if start is None:start=now
                    metric={"eval_resources/elapsed_sec":now-start}
                    for gpu in sample.get("gpu",[]):
                        k="eval_resources/gpu_"+str(gpu["index"])+"/"
                        metric[k+"vram_used_mib"]=float(gpu["memory_used_mib"])
                        metric[k+"vram_peak_observed_mib"]=float(gpu["vram_peak_observed_mib"])
                        metric[k+"utilization_pct"]=float(gpu["utilization_pct"])
                    for source,target in (("cpu_pct_one_core_100","process_cpu_pct_one_core_100"),
                                          ("peak_rss_mib","process_peak_rss_mib")):
                        if source in sample.get("process",{}):
                            metric["eval_resources/"+target]=float(sample["process"][source])
                    for source,target in (("cpu_pct","host_cpu_pct"),
                                          ("ram_used_mib","host_ram_used_mib"),
                                          ("ram_peak_observed_mib","host_ram_peak_observed_mib")):
                        if source in sample.get("host",{}):
                            metric["eval_resources/"+target]=float(sample["host"][source])
                    run.log(metric)
        resource_summary=args.input.with_suffix(".resource_summary.json")
        if resource_summary.exists():
            summary=json.loads(resource_summary.read_text())
            for gpu_index,mib in summary["gpu_peak_observed_mib"].items():
                run.summary["gpu_"+gpu_index+"_vram_peak_observed_mib"]=float(mib)
            run.summary["process_peak_rss_mib"]=float(summary["process_rss_peak_mib"])
            run.summary["host_ram_peak_observed_mib"]=float(summary["host_ram_peak_observed_mib"])
        run.finish()
    hf="local_zip_only"
    if not args.no_hf and os.getenv("HF_TOKEN"):
        from huggingface_hub import HfApi
        api=HfApi(token=os.environ["HF_TOKEN"])
        api.repo_info(repo_id=args.hf_repo,repo_type="dataset")
        api.upload_file(path_or_fileobj=str(archive),repo_id=args.hf_repo,
            repo_type="dataset",
            path_in_repo=(f"v174_checkpoint_pool/{result['algorithm']}/"
                          f"{result['split']}/{run_hash[:16]}.zip"),
            commit_message="V174 unpaired Warp checkpoint pool evidence")
        hf="uploaded_dataset"
    print(json.dumps(dict(status="EXPORTED",metrics_file=str(out),
         hf_archive=str(archive),wandb_mode=mode,hf_mode=hf,
         checkpoint_count=len(rows),warning="UNPAIRED: not valid for best checkpoint selection"),indent=2))


if __name__=="__main__":
    main()
