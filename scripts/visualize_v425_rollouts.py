#!/usr/bin/env python3
"""Render real NVIDIA Warp rollout MP4 videos (separate 3D & 2D per algo + combined 5-algo clips).

Phase 1 runs deterministic GPU/Warp rollouts sequentially on an identical held-out seed.
Phase 2 renders all MP4 clips in parallel across CPU cores using a spawn ProcessPoolExecutor
(zero CUDA inheritance) scheduled longest-first.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "research" / "zhang_xue" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.visualize_v425_3d_scene import (
    BG_AX, BG_FIG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, UAV_COLORS, UNC_CMAP,
    _as_confirmed_mask, _as_gcs_u_2d, _as_targets_xy, _build_pos_hist,
    _filter_blackouts, _filter_buildings,
)
from scripts.visualize_v425_single_clips import _check_vid_args, _safe_float, _safe_int
from scripts.visualize_v425_splitscreen import run_render_job

HAS_WARP = False
if __name__ != "__mp_main__":
    import torch
    from baselines_clean.provenance_v424 import world_contract_v424
    from baselines_clean.runtime_v424 import close_world_v424, make_world_v424
    from baselines_clean.unified_e2e_agents_v414 import agent_act
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
    from baselines_clean.v419_actor_bank import sha256_file
    from scripts.eval_pool4000.worker_v424 import build_model
    from scripts.gpu.one_hop_checkpoint_v383 import source_digest
    from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp

    if HAS_WARP:
        from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404

        @wp.kernel
        def _extract_gcs_u_map_v425(
            net: NetworkBuffersV67,
            ep_step: wp.array(dtype=wp.int32),
            out_u: wp.array(dtype=wp.float32),
            logm: float,
            eta: float,
            raw_count: int,
            zhang_max: int,
        ):
            c = wp.tid()
            m = _fuse_uq88_fp32_v404(net, 0, 6, c, int(ep_step[0]), logm, eta, raw_count, zhang_max)
            out_u[c] = m[2]

DEFAULT_ALGOS = ("matd3", "masac", "maddpg", "facmac", "mappo")
ALGO_LABELS = {
    "matd3": "MATD3", "masac": "MASAC", "maddpg": "MADDPG",
    "facmac": "FACMAC", "mappo": "MAPPO",
}


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg not found; install ffmpeg or imageio-ffmpeg") from exc


def _hf_download_run(repo_id: str, algo: str, seed_tag: int, cache_dir: Path, phys_digest: str) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    run_prefix = f"runs/v425_h200_ep40k_s50_st4_{algo}_seed{seed_tag}"
    token = os.environ.get("HF_TOKEN") or None

    def _get(rel: str) -> Path:
        return Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset",
            filename=f"{run_prefix}/{rel}", local_dir=str(cache_dir), token=token,
        ))

    contract = json.loads(_get("eval_pool4000/v424_runtime_contract.json").read_text(encoding="utf-8"))
    best_val = json.loads(_get("eval_pool4000/best_validation.json").read_text(encoding="utf-8"))
    heldout_raw = json.loads(_get("eval_pool4000/heldout_test.json").read_text(encoding="utf-8"))
    if not (isinstance(contract, dict) and isinstance(best_val, dict) and isinstance(heldout_raw, dict)):
        raise ValueError(f"{algo}: runtime/validation/heldout JSON must be objects")
    raw_m = heldout_raw.get("metrics") if isinstance(heldout_raw.get("metrics"), dict) else {}
    heldout_metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in raw_m.items() if not isinstance(v, (list, dict))}
    raw_step = best_val.get("best_actor_step")
    if not isinstance(raw_step, int) or isinstance(raw_step, bool) or raw_step < 0:
        raise ValueError(f"{algo}: invalid best_actor_step={raw_step!r}")
    best_step = raw_step
    ckpt_p = _get(f"ckpt/actor_bank/actor_step{best_step:08d}.pt")
    actual_sha = sha256_file(ckpt_p).lower()
    expected_sha = str(best_val.get("best_actor_sha256") or "").strip().lower()
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(f"{algo}: SHA256 missing or mismatch ({actual_sha} != {expected_sha})")
    wc = contract.get("world_contract"); w_dig = str(wc.get("source_digest") or "").strip() if isinstance(wc, dict) else ""
    if not w_dig:
        raise ValueError(f"{algo}: runtime contract missing world_contract.source_digest")
    if w_dig.lower() != phys_digest.lower():
        raise ValueError(f"{algo}: Warp physics source digest mismatch ({w_dig} != {phys_digest})")
    return {
        "algo": algo, "contract": contract, "best_val": best_val, "heldout": heldout_metrics,
        "best_step": best_step, "ckpt_path": ckpt_p, "ckpt_sha256": actual_sha,
    }


def _load_actor(bundle: Dict[str, Any], device: torch.device):
    model = build_model(bundle["contract"], device)
    payload = torch.load(bundle["ckpt_path"], map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "actor_state" not in payload:
        raise ValueError(f"{bundle['algo']}: checkpoint missing actor_state")
    if "algo" in payload and str(payload["algo"]).lower() != str(bundle["algo"]).lower():
        raise ValueError(f"{bundle['algo']}: checkpoint algo mismatch ({payload['algo']!r})")
    if "vector_step" in payload and (not isinstance(payload["vector_step"], int) or isinstance(payload["vector_step"], bool) or payload["vector_step"] != int(bundle["best_step"])):
        raise ValueError(f"{bundle['algo']}: checkpoint step mismatch ({payload['vector_step']} != {bundle['best_step']})")
    model.actor.load_state_dict(payload["actor_state"], strict=True)
    model.eval()
    return model


def _extract_static_scene(env) -> Dict[str, Any]:
    w = env.world
    buildings = [
        (
            float(r[0]), float(r[1]), float(r[2]),
            abs(float(r[3])) if float(r[3]) < 0.0 else float(r[2]),
            float(r[4]) if len(r) >= 5 else 75.0,
        )
        for r in w.build_wp.numpy()
    ]
    bo_scale = 1.0 if int(w.params.blackout_shape_id) == 2 else 50.0
    blackouts = [
        ((float(r[0]) + 0.5) * 50.0, (float(r[1]) + 0.5) * 50.0, float(r[2] if len(r) >= 3 else w.blackout_r) * bo_scale)
        for r in w.blackout_wp.numpy()
    ]
    t_idx = np.where(w.buffers["truth"].numpy()[0].astype(np.uint8) > 0)[0]
    targets_xy = np.stack([(t_idx % 20 + 0.5) * 50.0, (t_idx // 20 + 0.5) * 50.0], axis=1)
    return {
        "buildings": buildings, "blackouts": blackouts, "truth_indices": t_idx,
        "targets_xy": targets_xy, "fov_radius_m": float(w.params.fov_radius_m), "uav_alt_m": float(w.params.uav_alt_m),
    }


def _run_warp_rollout(bundle: Dict[str, Any], eval_seed: int, device: torch.device, max_steps: int) -> Dict[str, Any]:
    configure_strict_fp32()
    horizon = bundle["contract"].get("horizon", 200)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not isinstance(max_steps, int) or isinstance(max_steps, bool) or horizon <= 0 or max_steps < 0:
        raise ValueError(f"Invalid rollout steps: horizon={horizon!r}, max_steps={max_steps!r}")
    steps = min(horizon, max_steps) if max_steps > 0 else horizon
    sc_raw = bundle["contract"].get("scenario_contract")
    if sc_raw is not None and not isinstance(sc_raw, dict):
        raise ValueError(f"{bundle['algo']}: invalid scenario_contract")
    sc = sc_raw or {}
    env = make_world_v424(
        num_envs=1, horizon=horizon, device=device, seed=eval_seed,
        e_max_j=sc.get("e_max_j"),
        battery_drain_enabled=bool(sc.get("battery_drain_enabled", False)),
        continuous_aoi_penalty_w=float(0.0 if sc.get("continuous_aoi_penalty_w") is None else sc["continuous_aoi_penalty_w"]),
        lambda_b=float(0.0 if sc.get("lambda_b") is None else sc["lambda_b"]), w_aoi=float(0.0 if sc.get("w_aoi") is None else sc["w_aoi"]),
    )
    model = None
    try:
        expected_wc = bundle["contract"].get("world_contract")
        if expected_wc and world_contract_v424(env.world) != expected_wc:
            raise ValueError(f"{bundle['algo']}: V424 world physics contract differs from training")
        expected_sc = bundle["contract"].get("scenario_contract")
        if expected_sc and env._scenario_rule_v424.contract != expected_sc:
            raise ValueError(f"{bundle['algo']}: V424 scenario contract differs from training")
        model = _load_actor(bundle, device)
        obs = env.reset(seed=eval_seed)
        w = env.world
        scene = _extract_static_scene(env)
        wp_u_buf = wp.zeros(400, dtype=wp.float32, device=w.device)
        frames: List[Dict[str, Any]] = []
        cum_ret, cum_gcs_tx, cum_safety_viol = 0.0, 0, 0

        def _snap(
            step_i: int,
            dest_arr: np.ndarray,
            gcs_off: int,
            gcs_rx: int,
            cum_viol: int,
            step_viol: int,
            done_flag: bool,
        ):
            w._launch(_extract_gcs_u_map_v425, 400, [
                w.network.state, w.buffers["episode_step"], wp_u_buf,
                float(w.logmf), float(w.params.ds_aoi_eta),
                int(w.params.static_raw_count), int(w.params.zhang_max_fusion_v364),
            ])
            if str(w.device).startswith("cuda"):
                wp.synchronize_device(w.device)
            gcs_u = wp_u_buf.numpy().reshape(20, 20).copy()
            tp_key = "gcs_tp_active" if w.params.enable_tp_unlatch else "gcs_tp"
            confirmed_mask = w.buffers[tp_key].numpy()[0][scene["truth_indices"]] > 0
            return {
                "step": step_i, "pos_xy": w.buffers["pos_xy"].numpy()[0].copy(), "gcs_u": gcs_u,
                "confirmed_mask": confirmed_mask, "confirmed_count": int(confirmed_mask.sum()),
                "unc_sum": float(gcs_u.sum()), "cum_return": float(cum_ret),
                "safety_viol": int(cum_viol), "step_safety_viol": int(step_viol),
                "dest": dest_arr.copy(), "gcs_tx_cum": int(cum_gcs_tx),
                "gcs_offered": int(gcs_off), "gcs_received": int(gcs_rx), "done": bool(done_flag),
            }

        frames.append(_snap(0, np.full((6,), -1, dtype=np.int32), 0, 0, 0, 0, False))
        active = True
        for t in range(1, steps + 1):
            if active:
                with torch.inference_mode():
                    cont, disc = agent_act(model, obs, deterministic=True)
                _, reward, _term, _trunc, done, info = env.step(cont, disc, auto_reset=False)
                if str(w.device).startswith("cuda"):
                    wp.synchronize_device(w.device)
                cum_ret += float(reward[0].item())
                cum_gcs_tx += _safe_int(info["gcs_tx_count"][0].item(), 0)
                # zhang_violations is a per-step counter; accumulate monotonically across active steps
                step_viol = int(w.buffers["zhang_violations"].numpy()[0].sum())
                cum_safety_viol += step_viol
                dest = w.network._dest_buf.numpy()[0].astype(np.int32)
                # pdr_gcs_offered / pdr_gcs_received are cumulative episode counters
                g_off = _safe_int(info["gcs_offered"][0].item(), 0)
                g_rx = _safe_int(info["gcs_received"][0].item(), 0)
                active = not bool(done[0].item())
                if active:
                    obs = info["reset_obs"]
            else:
                step_viol = 0
                dest = np.full((6,), -1, dtype=np.int32)
                g_off, g_rx = frames[-1]["gcs_offered"], frames[-1]["gcs_received"]
            frames.append(_snap(t, dest, g_off, g_rx, cum_safety_viol, step_viol, not active))
        return {"scene": scene, "frames": frames, "horizon": steps}
    finally:
        del model
        try:
            close_world_v424(env)
        finally:
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()


def _save_comparison_png(results: List[Dict[str, Any]], eval_seed: int, out_png: Path) -> None:
    if not results:
        return
    for item in results:
        if not item["rollout"]["frames"]:
            raise ValueError(f"_save_comparison_png({item.get('algo', '?')}): rollout contains no frames")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n_res = len(results)
    fig_w = max(8.8, 4.2 * n_res)
    fig_h = 5.0 if n_res <= 2 else 4.6
    fig, axes = plt.subplots(1, n_res, figsize=(fig_w, fig_h), dpi=130, facecolor=BG_FIG)
    try:
        axes = [axes] if n_res == 1 else list(axes)
        for ax, item in zip(axes, results):
            scene, frames = item["rollout"]["scene"], item["rollout"]["frames"]
            fr = frames[-1]
            pos_hist = _build_pos_hist(frames)
            ax.set_facecolor(BG_AX)
            ax.imshow(_as_gcs_u_2d(fr.get("gcs_u")), origin="lower", extent=[0, 1000, 0, 1000], cmap=UNC_CMAP, vmin=0.0, vmax=1.0, alpha=0.95)
            for cx, cy, hx, hy in _filter_buildings(scene, need_h=False):
                ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#cbd5e1", ec="#475569", lw=0.6, alpha=0.82))
            for bx, by, br in _filter_blackouts(scene):
                ax.add_patch(Circle((bx, by), br, fc="#ef4444", ec="#dc2626", lw=1.1, ls="--", alpha=0.20, hatch="///"))
                ax.text(
                    bx, by, "NO RF", color="#991b1b", fontsize=5.8, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#fee2e2", ec="#dc2626", lw=0.5, alpha=0.88),
                )
            for u in range(min(6, pos_hist.shape[1])):
                tx_h, ty_h = pos_hist[:, u, 0], pos_hist[:, u, 1]
                fin = np.isfinite(tx_h) & np.isfinite(ty_h)
                ax.plot(np.where(fin, tx_h, np.nan), np.where(fin, ty_h, np.nan), color=UAV_COLORS[u], lw=1.15, alpha=0.85)
            txy = _as_targets_xy(scene.get("targets_xy"))
            n_tgt = max(1, len(txy))
            ok = _as_confirmed_mask(fr.get("confirmed_mask"), txy.shape[0])
            fin_t = np.isfinite(txy[:, 0]) & np.isfinite(txy[:, 1])
            ax.scatter(txy[(~ok) & fin_t, 0], txy[(~ok) & fin_t, 1], color="#ea580c", marker="^", s=20, edgecolors="#ffffff", lw=0.4)
            ax.scatter(txy[ok & fin_t, 0], txy[ok & fin_t, 1], color="#16a34a", marker="*", s=54, edgecolors="#052e16", lw=0.4)
            ax.scatter([0.0], [0.0], color="#f59e0b", marker="D", s=44, edgecolors="#78350f", lw=0.8)
            for sp in ax.spines.values():
                sp.set_color(BORDER_SUBTLE)
                sp.set_linewidth(0.8)
            ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_xticks([]); ax.set_yticks([])
            algo_k = str(item.get("algo") or "unknown").strip().lower()
            lbl = ALGO_LABELS.get(algo_k, algo_k.upper())
            ax.set_title(
                f"{lbl} (step {item.get('best_step') if item.get('best_step') is not None else '?'})\n"
                f"Ret {_safe_float(fr.get('cum_return')):+.0f} | Tgt {_safe_int(fr.get('confirmed_count'))}/{n_tgt} | "
                f"Unc {_safe_float(fr.get('unc_sum')):.0f} | Viol {_safe_int(fr.get('safety_viol'))}",
                color=TEXT_PRIMARY, fontsize=8.6, fontweight="bold", pad=5,
            )
        fig.suptitle(
            f"V425 Best Checkpoints — Identical Held-Out Warp World (Seed {eval_seed})",
            color=TEXT_PRIMARY, fontsize=10.8 if n_res <= 2 else 12.0, fontweight="bold", y=0.98,
        )
        footer_txt = (
            "Light Blue/White Floor = DS Uncertainty (Blue = Unexplored, White = Explored)  |  Red Hatched = No-RF Blackout\n"
            "Orange ▲ = Pending Target  |  Green ★ = Confirmed Target  |  Viol = Cumulative Safety Violations"
            if n_res <= 2
            else (
                "Light Blue/White Floor = DS Uncertainty (Blue = Unexplored, White = Explored)  |  "
                "Red Hatched = No-RF Blackout  |  Orange ▲ = Pending  |  Green ★ = Confirmed  |  Viol = Cumulative Safety Violations"
            )
        )
        fig.text(
            0.5, 0.015, footer_txt,
            color=TEXT_MUTED, fontsize=7.4 if n_res <= 2 else 7.6, ha="center", va="bottom",
        )
        fig.tight_layout(rect=[0, 0.075 if n_res <= 2 else 0.04, 1, 0.93])
        fig.savefig(out_png, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Render separate 3D & 2D NVIDIA Warp MP4 clips (per-algo + combined).")
    p.add_argument("--repo-id", default="duy95/uav_v425_baselines")
    p.add_argument("--algos", default=",".join(DEFAULT_ALGOS))
    p.add_argument("--train-seed", type=int, default=44)
    p.add_argument("--eval-seed", type=int, default=20260401)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full horizon (200 steps)")
    p.add_argument("--workers", type=int, default=0, help="0 = auto CPU workers (max 4, spawn)")
    p.add_argument("--out-dir", default="artifacts/uav_v425_videos")
    p.add_argument("--cache-dir", default="artifacts/hf_v425_cache")
    p.add_argument("--zip", action="store_true", help="Optional: also bundle all MP4s into one ZIP")
    args = p.parse_args()

    algos = list(dict.fromkeys(a.strip().lower() for a in args.algos.split(",") if a.strip()))
    if not algos:
        raise ValueError("--algos must specify at least 1 algorithm")
    bad_algos = [a for a in algos if a not in ALGO_LABELS]
    if bad_algos:
        raise ValueError(f"--algos contains unsupported algorithm(s): {bad_algos}; allowed={sorted(ALGO_LABELS)}")
    _check_vid_args(args.fps, args.dpi)
    if args.max_steps < 0 or args.workers < 0:
        raise ValueError(f"Invalid render params: max_steps={args.max_steps}, workers={args.workers}")
    if not HAS_WARP:
        raise RuntimeError("NVIDIA Warp is required to run V425 rollout visualization.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = _find_ffmpeg()
    phys_digest = source_digest()
    n_workers = max(1, min(4, os.cpu_count() or 1)) if args.workers == 0 else args.workers
    print(f"[VIS] device={device} | algos={algos} | eval_seed={args.eval_seed} | fps={args.fps} | workers={n_workers}")

    # Phase 1: Authentic NVIDIA Warp rollouts (GPU/CUDA) -> plain CPU NumPy frames
    bundles, results = [], []
    for algo in algos:
        t0 = time.perf_counter()
        bundle = _hf_download_run(args.repo_id, algo, args.train_seed, cache_dir, phys_digest)
        rollout = _run_warp_rollout(bundle, args.eval_seed, device, args.max_steps)
        last = rollout["frames"][-1]
        n_tgt_ro = max(1, len(rollout["scene"]["targets_xy"]))
        print(
            f"[VIS] Rollout {algo.upper()} ({time.perf_counter() - t0:.1f}s) | "
            f"Ret={_safe_float(last.get('cum_return')):+.1f} Tgt={_safe_int(last.get('confirmed_count'))}/{n_tgt_ro} "
            f"Unc={_safe_float(last.get('unc_sum')):.1f} CumViol={_safe_int(last.get('safety_viol'))}"
        )
        bundles.append((bundle, rollout))
        results.append({"algo": algo, "best_step": bundle["best_step"], "rollout": rollout})

    comp_png = out_dir / f"uav_v425_5algos_comparison_seed{args.eval_seed}.png"
    _save_comparison_png(results, args.eval_seed, comp_png)

    # Phase 2: Schedule all MP4 renders longest-first across CPU workers (spawn = zero CUDA fork)
    jobs: List[Tuple[str, str, Dict[str, Any]]] = []
    rel_sp3d = f"combined/uav_v425_5algos_3d_sidebyside_seed{args.eval_seed}.mp4"
    rel_sp2d = f"combined/uav_v425_5algos_2d_sidebyside_seed{args.eval_seed}.mp4"
    rel_cmp = f"combined/uav_v425_5algos_comparison_telemetry_seed{args.eval_seed}.mp4"
    sp3d_name = rel_sp3d if len(results) >= 2 else None
    sp2d_name = rel_sp2d if len(results) >= 2 else None
    cmp_name = rel_cmp if len(results) >= 2 else None

    if sp3d_name:
        jobs.append(("split_3d", str(out_dir / sp3d_name), {
            "results": results, "eval_seed": args.eval_seed, "ffmpeg": ffmpeg, "fps": args.fps, "dpi": args.dpi,
        }))
    for bundle, rollout in bundles:
        rel_3d = f"3d/uav_v425_{bundle['algo']}_3d_best_step{bundle['best_step']}_seed{args.eval_seed}.mp4"
        jobs.append(("single_3d", str(out_dir / rel_3d), {
            "bundle": bundle, "rollout": rollout, "eval_seed": args.eval_seed,
            "ffmpeg": ffmpeg, "fps": args.fps, "dpi": args.dpi, "phys_digest": phys_digest,
        }))
    if sp2d_name:
        jobs.append(("split_2d", str(out_dir / sp2d_name), {
            "results": results, "eval_seed": args.eval_seed, "ffmpeg": ffmpeg, "fps": args.fps, "dpi": args.dpi,
        }))
    if cmp_name:
        jobs.append(("cmp_telemetry", str(out_dir / cmp_name), {
            "results": results, "eval_seed": args.eval_seed, "ffmpeg": ffmpeg, "fps": args.fps, "dpi": args.dpi,
        }))
    for bundle, rollout in bundles:
        rel_2d = f"2d/uav_v425_{bundle['algo']}_2d_best_step{bundle['best_step']}_seed{args.eval_seed}.mp4"
        jobs.append(("single_2d", str(out_dir / rel_2d), {
            "bundle": bundle, "rollout": rollout, "eval_seed": args.eval_seed,
            "ffmpeg": ffmpeg, "fps": args.fps, "dpi": args.dpi, "phys_digest": phys_digest,
        }))

    t_render = time.perf_counter()
    if n_workers == 1 or len(jobs) <= 1:
        for job in jobs:
            fname, dt, sz = run_render_job(job)
            print(f"[VIS] Rendered {fname} in {dt:.1f}s ({sz / 1e6:.2f} MB)")
    else:
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(_v, "1")
        ctx = multiprocessing.get_context("spawn")
        ex = ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=ctx)
        try:
            futs = [ex.submit(run_render_job, job) for job in jobs]
            for fut in as_completed(futs):
                fname, dt, sz = fut.result()
                print(f"[VIS] Rendered {fname} in {dt:.1f}s ({sz / 1e6:.2f} MB)")
        except BaseException:
            try:
                for _p in list((getattr(ex, "_processes", None) or {}).values()):
                    try:
                        if _p.is_alive(): _p.terminate(); _p.join(timeout=2)
                        if _p.is_alive(): _p.kill()
                    except (OSError, ValueError):
                        pass
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
    print(f"[VIS] All {len(jobs)} clips rendered in {time.perf_counter() - t_render:.1f}s wall-clock.")

    manifest_rows = []
    for bundle, rollout in bundles:
        algo = bundle["algo"]
        rel_3d = f"3d/uav_v425_{algo}_3d_best_step{bundle['best_step']}_seed{args.eval_seed}.mp4"
        rel_2d = f"2d/uav_v425_{algo}_2d_best_step{bundle['best_step']}_seed{args.eval_seed}.mp4"
        mp4_3d, mp4_2d = out_dir / rel_3d, out_dir / rel_2d
        last = rollout["frames"][-1]
        manifest_rows.append({
            "algo": algo, "best_actor_step": bundle["best_step"], "actor_sha256": bundle["ckpt_sha256"],
            "mp4_3d_file": rel_3d, "mp4_3d_sha256": sha256_file(mp4_3d), "mp4_3d_bytes": mp4_3d.stat().st_size,
            "mp4_2d_file": rel_2d, "mp4_2d_sha256": sha256_file(mp4_2d), "mp4_2d_bytes": mp4_2d.stat().st_size,
            "rollout_eval_seed": args.eval_seed, "rollout_steps": rollout["horizon"],
            "rollout_return": (last["cum_return"] if math.isfinite(last["cum_return"]) else None),
            "rollout_confirmed_targets": last["confirmed_count"],
            "rollout_total_targets": max(1, len(rollout["scene"]["targets_xy"])),
            "rollout_gcs_uncertainty_sum": (last["unc_sum"] if math.isfinite(last["unc_sum"]) else None),
            "rollout_safety_violations": last["safety_viol"],
            "rollout_gcs_offered": last["gcs_offered"], "rollout_gcs_received": last["gcs_received"],
            "test4000_reference": bundle["heldout"],
        })

    manifest_p = out_dir / f"uav_v425_visualization_manifest_seed{args.eval_seed}.json"
    manifest_p.write_text(json.dumps({
        "repo_id": args.repo_id, "eval_seed": args.eval_seed, "device": str(device),
        "world_source_digest": phys_digest, "splitscreen_3d_mp4": sp3d_name,
        "splitscreen_2d_mp4": sp2d_name, "comparison_telemetry_mp4": cmp_name, "videos": manifest_rows,
    }, indent=2, allow_nan=False), encoding="utf-8")

    if args.zip:
        zip_p = out_dir / f"uav_v425_5algos_videos_seed{args.eval_seed}.zip"
        with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_STORED) as zf:
            for rel in (sp3d_name, sp2d_name, cmp_name):
                if rel: zf.write(out_dir / rel, arcname=rel)
            for row in manifest_rows:
                zf.write(out_dir / row["mp4_3d_file"], arcname=row["mp4_3d_file"])
                zf.write(out_dir / row["mp4_2d_file"], arcname=row["mp4_2d_file"])
            if comp_png.is_file(): zf.write(comp_png, arcname=comp_png.name)
            zf.write(manifest_p, arcname=manifest_p.name)
        print(f"\n[VIS] ZIP ready: {zip_p} ({zip_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
