"""Create descriptive tables and scientific figures from saved probe evidence.

No training, model selection, p-values, or convergence claims. A sampled peak
means the maximum over saved measurement points, not over every update.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def collect():
    rows = []
    for path in sorted(EVIDENCE.rglob("*.json")):
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or report.get("schema") != "V396_MATD3_MEASURED_PROBE":
            continue
        trajectory = report["trajectory"]
        args = report["args"]
        final = trajectory[-1]
        evaluation = report.get("run_summary", {}).get("last_eval", {})
        row = {
            "evidence": str(path.relative_to(ROOT)),
            "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "case": path.stem,
            "mode": args["mode"], "device": report["device"],
            "world_device": report.get("world_device", "cpu" if args["mode"] == "online" else None),
            "gpu_learner": report["gpu_learner"], "gpu_world": report["gpu_world"],
            "strict_fp32": report["strict_fp32"], "seed": args["seed"],
            "updates": final["update"], "measurement_interval": args["every"],
            "lambda": args["weight"], "actor_lr": args["actor_lr"],
            "critic_lr": args["critic_lr"], "reward_scale": args["reward_scale"],
            "feature_norm": bool(args.get("actor_feature_norm") or args.get("experimental_actor_feature_norm")),
            "feature_norm_implementation": "native" if args.get("actor_feature_norm") else (
                "hook" if args.get("experimental_actor_feature_norm") else "off"),
            "final_saturation_pct": final["tanh099_pct_active"],
            "sampled_peak_saturation_pct": max(x["tanh099_pct_active"] or 0 for x in trajectory),
            "final_max_abs_z": final["abs_z_max"],
            "final_mean_tanh_derivative": final["derivative_mean_active"],
            "final_feature_norm_mean": final.get("penultimate_feature_norm", {}).get("mean"),
            "dataset_sha256": report.get("dataset_sha256"),
            "matd3_sha256": report["matd3_sha256"], "probe_sha256": report["probe_sha256"],
            "peak_cuda_allocated_mib": report.get("peak_cuda_allocated_mib"),
            "convergence_proven": False,
        }
        for key in ("eval_return_mean", "eval_return_std", "eval_coverage_mean", "eval_aoi_mean",
                    "eval_energy_mean", "eval_collision_rate", "eval_matured_pdr_pct",
                    "eval_matured_valid_offered", "eval_matured_valid_received", "eval_overflow"):
            row[key] = evaluation.get(key)
        rows.append(row)
    return rows


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out = ROOT / "plots"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    cases = [("baseline", "Baseline", "#3366AA"), ("l2_0.1", "Pre-tanh L2 = 0.1", "#CC7722"),
             ("l2_1", "Pre-tanh L2 = 1", "#9467BD"),
             ("feature_norm", "Unit feature norm", "#168578")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for name, label, color in cases:
        report = json.loads((EVIDENCE / "gpu/offline_extended" / f"seed44_{name}.json").read_text())
        tr = report["trajectory"]
        axes[0].plot([x["update"] for x in tr], [x["tanh099_pct_active"] for x in tr],
                     label=label, color=color, marker="o", ms=3)
        axes[1].plot([x["update"] for x in tr], [x["derivative_mean_active"] for x in tr],
                     label=label, color=color, marker="o", ms=3)
    axes[0].set(ylabel="Active learned outputs with |tanh(z)| > 0.99 (%)", ylim=(-2, 102))
    axes[1].set(ylabel="Mean tanh derivative on active learned outputs", ylim=(-.02, 1.02))
    for ax in axes:
        ax.set(xlabel="CUDA learner updates")
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=9)
    fig.suptitle("Fixed real replay (512 transitions), seed 44, strict FP32\nSaved points every 100 updates; this is not an online convergence test")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"offline_saturation_1000.{ext}", dpi=180)
    plt.close(fig)

    index = json.loads((EVIDENCE / "gpu/online_cpu_world_cuda_learner/index.json").read_text())
    lookup = {row["label"]: row for row in index}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    x = np.arange(3)
    variants = [("baseline", "Baseline", "#3366AA"), ("feature_norm", "Unit feature norm", "#168578"),
                ("feature_norm_l2_0.1", "Unit norm + L2 0.1", "#CC7722")]
    for j, (name, label, color) in enumerate(variants):
        records = [lookup[f"seed{s}_{name}"] for s in (44, 45, 46)]
        axes[0].bar(x + (j-1)*.25, [r["final_sat"] for r in records], .24, label=label, color=color)
        axes[1].bar(x + (j-1)*.25, [r["eval"]["eval_return_mean"] for r in records], .24, color=color)
        axes[2].bar(x + (j-1)*.25, [100*r["eval"]["eval_coverage_mean"] for r in records], .24, color=color)
    axes[0].set(ylabel="Final saturation (%)", ylim=(0, 110))
    axes[1].set(ylabel="Evaluation return (higher is better)")
    axes[2].set(ylabel="GCS true-target coverage (%)")
    axes[0].legend(fontsize=8, loc="upper right")
    for ax in axes:
        ax.set_xticks(x, ["44", "45", "46"])
        ax.set_xlabel("Training / World seed")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Real CPU World + CUDA learner: 288 updates / 2,560 transitions per run\nLower saturation does not guarantee higher return (see seed 45)")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"online_cuda_tradeoffs.{ext}", dpi=180)
    plt.close(fig)


def main():
    rows = collect()
    (ROOT / "EXPERIMENTS_SUMMARY.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (ROOT / "EXPERIMENTS_SUMMARY.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    figures()
    print(f"Summarized {len(rows)} saved probes; wrote CSV/JSON and four figure files")


if __name__ == "__main__":
    main()
