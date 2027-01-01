#!/usr/bin/env python3
"""Plot 4 IEEE Zhang-Fig.10-style evaluation convergence figures from HuggingFace.

Downloads/reads the 161 independent 100-episode validation snapshots
(`eval_pool4000/validation_snapshots.jsonl.shards/*.jsonl.zst`) for all 5
V425 baselines (`MAPPO`, `MASAC`, `FACMAC`, `MATD3`, `MADDPG`) and exports
4 individual 300-DPI PNG + vector PDF figures plus a 1x4 combined figure
matching Zhang et al. (IEEE TIV 2024) Fig. 10 styling.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zstandard as zstd
from huggingface_hub import hf_hub_download

ALGOS: Tuple[Tuple[str, str, str], ...] = (
    ("mappo", "MAPPO", "#262626"),
    ("masac", "MASAC", "#2a9d8f"),
    ("facmac", "FACMAC", "#3b82f6"),
    ("matd3", "MATD3", "#e63946"),
    ("maddpg", "MADDPG", "#9b5de5"),
)

METRICS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("episode_return", "Episode reward", "(a)", "fig10a_episode_reward", "lower right"),
    ("gcs_true_targets", "Number of targets found", "(b)", "fig10b_targets_found", "lower right"),
    ("gcs_uncertainty_sum", "Uncertainty", "(c)", "fig10c_uncertainty", "upper right"),
    ("safety_uav_step_events", "Collisions", "(d)", "fig10d_collisions", "upper right"),
)


def _setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _load_eval_series(repo_id: str, algo: str, train_seed: int, cache_dir: Path) -> Dict[str, np.ndarray]:
    pref = f"runs/v425_h200_ep40k_s50_st4_{algo}_seed{train_seed}/eval_pool4000/validation_snapshots.jsonl.shards"
    token = os.environ.get("HF_TOKEN") or None
    idx_p = Path(hf_hub_download(
        repo_id=repo_id, repo_type="dataset",
        filename=f"{pref}/index.json", local_dir=str(cache_dir), token=token,
    ))
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    rows: List[dict] = []
    for sh in idx["shards"]:
        zst_p = Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset",
            filename=f"{pref}/{sh['file']}", local_dir=str(cache_dir), token=token,
        ))
        dctx = zstd.ZstdDecompressor()
        with zst_p.open("rb") as f:
            raw = dctx.stream_reader(f).read().decode("utf-8")
        for line in raw.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["vector_step"]))

    vsteps = np.array([int(r["vector_step"]) for r in rows], dtype=np.float64)
    out: Dict[str, np.ndarray] = {
        "vector_step": vsteps,
        "env_step": vsteps * 1024.0,
        "episode": (vsteps * 1024.0) / 200.0,
    }
    for key, _, _, _, _ in METRICS:
        means, cis = [], []
        for r in rows:
            recs = r["metrics"]["episode_records"]
            vals = np.array([float(ep[key]) for ep in recs], dtype=np.float64)
            means.append(float(vals.mean()))
            # 95% confidence interval across the 100 independent validation episodes
            cis.append(1.96 * float(vals.std(ddof=1)) / np.sqrt(max(1, len(vals))))
        out[f"{key}_mean"] = np.array(means, dtype=np.float64)
        out[f"{key}_ci"] = np.array(cis, dtype=np.float64)
    return out


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y.copy()
    half = window // 2
    res = np.empty_like(y)
    n = len(y)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        res[i] = y[lo:hi].mean()
    return res


def _draw_panel(
    ax, data: Dict[str, Dict[str, np.ndarray]], metric_key: str, ylabel: str,
    legend_loc: str, x_mode: str, smooth_w: int,
) -> None:
    if x_mode == "env_step":
        x_scale, x_label, x_lim, x_ticks = 1e6, r"Environment step ($\times 10^6$)", (0.0, 8.2), [0, 2, 4, 6, 8]
    else:
        x_scale, x_label, x_lim, x_ticks = 1e4, r"Episode ($\times 10^4$)", (0.0, 4.1), [0.0, 1.0, 2.0, 3.0, 4.0]

    for algo, label, color in ALGOS:
        d = data[algo]
        x = d[x_mode] / x_scale
        y = _smooth(d[f"{metric_key}_mean"], smooth_w)
        ci = _smooth(d[f"{metric_key}_ci"], smooth_w)
        zord = 5 if algo == "mappo" else 3
        lw = 1.55 if algo == "mappo" else 1.25
        ax.plot(x, y, color=color, lw=lw, label=label, zorder=zord)
        ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.16, lw=0.0, zorder=zord - 1)

    ax.set_xlim(*x_lim)
    ax.set_xticks(x_ticks)
    ax.set_xlabel(x_label, labelpad=3)
    ax.set_ylabel(ylabel, labelpad=3)
    if metric_key == "episode_return":
        ax.set_ylim(-56000, 3000)
        ax.axhline(0.0, color="#999999", lw=0.6, ls="--", zorder=1)
    elif metric_key == "gcs_true_targets":
        ax.set_ylim(0, 21.5)
    elif metric_key == "gcs_uncertainty_sum":
        ax.set_ylim(95, 395)
    elif metric_key == "safety_uav_step_events":
        ax.set_ylim(0, 2200)
    ax.legend(loc=legend_loc, frameon=False, handlelength=1.6, labelspacing=0.32, borderpad=0.3)


def _export_suite(
    data: Dict[str, Dict[str, np.ndarray]], out_dir: Path, x_mode: str, smooth_w: int
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "envstep" if x_mode == "env_step" else "episode"

    # 1) 4 individual publication figures (matching IEEE single-column aspect)
    for key, ylabel, _sub, stem, loc in METRICS:
        fig, ax = plt.subplots(figsize=(4.4, 3.45), dpi=300)
        _draw_panel(ax, data, key, ylabel, loc, x_mode, smooth_w)
        fig.tight_layout(pad=0.6)
        fig.savefig(out_dir / f"{stem}_{suffix}.png", dpi=300)
        fig.savefig(out_dir / f"{stem}_{suffix}.pdf")
        plt.close(fig)

    # 2) Combined 1x4 figure matching Zhang et al. Fig. 10 layout
    fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.45), dpi=300)
    for ax, (key, ylabel, sub, _stem, loc) in zip(axes, METRICS):
        _draw_panel(ax, data, key, ylabel, loc, x_mode, smooth_w)
        ax.text(0.5, -0.26, sub, transform=ax.transAxes, ha="center", va="top", fontsize=10.5)
    fig.tight_layout(pad=0.8, w_pad=1.4)
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_dir / f"fig10_all4_combined_{suffix}.png", dpi=300)
    fig.savefig(out_dir / f"fig10_all4_combined_{suffix}.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot 4 IEEE Zhang-Fig.10 evaluation curves from HuggingFace.")
    p.add_argument("--repo-id", default="duy95/uav_v425_baselines")
    p.add_argument("--train-seed", type=int, default=44)
    p.add_argument("--smooth", type=int, default=5, help="Centered moving-average window over eval checkpoints")
    p.add_argument("--cache-dir", default="artifacts/hf_eval_cache")
    p.add_argument("--out-dir", default="/home/aduy/Downloads/zhang_fig10_eval_plots")
    args = p.parse_args()

    _setup_ieee_style()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    data = {algo: _load_eval_series(args.repo_id, algo, args.train_seed, cache_dir) for algo, _, _ in ALGOS}

    _export_suite(data, out_dir, "env_step", args.smooth)
    _export_suite(data, out_dir / "by_episode", "episode", args.smooth)
    print(f"DONE: exported env_step suite -> {out_dir}")
    print(f"DONE: exported episode suite  -> {out_dir / 'by_episode'}")


if __name__ == "__main__":
    main()
