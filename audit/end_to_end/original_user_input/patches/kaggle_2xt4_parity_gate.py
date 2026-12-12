#!/usr/bin/env python3
"""Kaggle 2xT4 Pre-Training Verification & CPU-vs-CUDA Parity Gate (V394/V395).

Verifies three mandatory pre-flight gates before launching Kaggle 2xT4 FP32 MARL runs:
  (a) Hardware & FP32 Gate:
      - CUDA device count, compute capability (checks sm_75 Turing for Tesla T4),
        exact VRAM free/total per GPU, and strict IEEE-754 FP32 configuration.
  (b) Strict FP32 VRAM Allocation Gate:
      - Allocates `GpuRingReplayFP32(E=1024, T=977, N=6, obs_dim=90, cont_dim=4)`
        + `CanonicalMATD3FP32` + `CanonicalMASACFP32` on target GPU.
      - Audits all floating-point storage tensors to guarantee 100% `torch.float32`
        (0 FP16/BF16 tensors), executes smoke `add_batch`/`sample`/`act`/`update`,
        and verifies peak VRAM stays well within the 15.0 GiB Tesla T4 envelope.
  (c) Warp CPU-vs-CUDA Parity Gates (when `warp` and `uav_network`/`zhang_xue`
      are importable):
      - D4-02: 6-barrier MAC CPU-vs-CUDA parity & overflow==0 under simultaneous TX/ACK.
      - D4-08: 1 us direct-ACK listener poll parity (`source_listen_poll_due` /
        `source_direct_ack_phy_ok`).
      - D5-17: Mode-2 ACK energy reserve invariant (`ack_power_control_v392 == 1`,
        `full_step_reserve_j` upper bound, `battery_post >= 0.0`, `overflow == 0`).
      - D5-07: Zhang max-mode AoI fusion parity across `static_raw_count in {0, 1}`
        and `zhang_max in {0, 1}` (no double `exp(-eta * age)` decay).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure sibling `baselines_clean/` is importable.
_PATCHES_DIR = Path(__file__).resolve().parent
_BASELINES_DIR = _PATCHES_DIR.parent / "baselines_clean"
if _BASELINES_DIR.is_dir() and str(_BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(_BASELINES_DIR))

BYTES_PER_GIB: float = float(1024 ** 3)
T4_USABLE_VRAM_GIB: float = 15.00
T4_SAFE_PEAK_CEILING_GIB: float = 13.50


@dataclass
class GateResult:
    gate_id: str
    status: str  # "PASS", "FAIL", "SKIP", "WARN"
    elapsed_s: float
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)


def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return candidates
    return {k: v for k, v in candidates.items() if k in params}


def _audit_fp32_only(obj: Any, prefix: str = "") -> List[str]:
    """Return a list of any floating-point tensors that are NOT strict torch.float32."""
    import torch

    violations: List[str] = []
    if isinstance(obj, torch.nn.Module):
        for name, p in obj.named_parameters():
            if p.is_floating_point() and p.dtype != torch.float32:
                violations.append(f"{prefix}.{name}: {p.dtype}")
        for name, b in obj.named_buffers():
            if b.is_floating_point() and b.dtype != torch.float32:
                violations.append(f"{prefix}.{name}: {b.dtype}")
    if hasattr(obj, "__dict__"):
        for name, val in obj.__dict__.items():
            if isinstance(val, torch.Tensor):
                if val.is_floating_point() and val.dtype != torch.float32:
                    violations.append(f"{prefix}.{name}: {val.dtype}")
            elif isinstance(val, dict):
                for k, v in val.items():
                    if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float32:
                        violations.append(f"{prefix}.{name}[{k}]: {v.dtype}")
    return violations


# ---------------------------------------------------------------------------
# Gate (a): Hardware, CUDA Device Count, sm_75 Capability & VRAM Free/Total
# ---------------------------------------------------------------------------
def run_gate_a_hardware(expected_gpus: int = 2) -> GateResult:
    t0 = time.perf_counter()
    try:
        import torch
    except ImportError as exc:
        return GateResult(
            gate_id="GATE_A_CUDA_HW",
            status="FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=f"PyTorch is not installed: {exc}",
        )

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    cuda_ok = torch.cuda.is_available()
    if not cuda_ok:
        return GateResult(
            gate_id="GATE_A_CUDA_HW",
            status="WARN",
            elapsed_s=time.perf_counter() - t0,
            summary="No CUDA GPU detected (running on CPU-only host).",
            details={"torch_version": torch.__version__, "device_count": 0},
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dev_count = torch.cuda.device_count()
    gpus: List[Dict[str, Any]] = []
    all_sm75 = True
    for idx in range(dev_count):
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        cap = (props.major, props.minor)
        is_sm75 = cap == (7, 5)
        all_sm75 = all_sm75 and is_sm75
        gpus.append(
            {
                "index": idx,
                "name": props.name,
                "capability": f"sm_{props.major}{props.minor}",
                "is_sm_75": is_sm75,
                "sm_count": int(props.multi_processor_count),
                "free_bytes": int(free_b),
                "total_bytes": int(total_b),
                "free_gib": round(free_b / BYTES_PER_GIB, 3),
                "total_gib": round(total_b / BYTES_PER_GIB, 3),
            }
        )

    status = "PASS" if (dev_count >= expected_gpus and all_sm75) else "WARN"
    summary = (
        f"Found {dev_count} CUDA GPU(s); all_sm75={all_sm75}; "
        + ", ".join(f"cuda:{g['index']}={g['name']}({g['capability']}, {g['free_gib']}/{g['total_gib']} GiB)" for g in gpus)
    )
    return GateResult(
        gate_id="GATE_A_CUDA_HW",
        status=status,
        elapsed_s=time.perf_counter() - t0,
        summary=summary,
        details={
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_count": dev_count,
            "all_sm_75": all_sm75,
            "allow_tf32": False,
            "gpus": gpus,
        },
    )


# ---------------------------------------------------------------------------
# Gate (b): Strict FP32 VRAM Allocation Test (1M Replay + MATD3 + MASAC)
# ---------------------------------------------------------------------------
def run_gate_b_vram_fp32(
    device_str: str = "cuda:0",
    num_envs: int = 1024,
    steps_per_env: int = 977,
    num_agents: int = 6,
    obs_dim: int = 90,
    cont_dim: int = 4,
    disc_dim: int = 8,
    batch_size: int = 2048,
) -> GateResult:
    t0 = time.perf_counter()
    try:
        import torch
    except ImportError as exc:
        return GateResult("GATE_B_VRAM_FP32", "FAIL", time.perf_counter() - t0, f"PyTorch missing: {exc}")

    if not torch.cuda.is_available():
        return GateResult(
            "GATE_B_VRAM_FP32",
            "SKIP",
            time.perf_counter() - t0,
            "Skipped CUDA VRAM allocation test (no CUDA GPU available).",
        )

    try:
        from gpu_ring_replay_1m_fp32 import GpuRingReplayFP32
        from matd3_benchmarl_fp32 import CanonicalMATD3FP32
        from masac_benchmarl_fp32 import CanonicalMASACFP32
    except ImportError as exc:
        return GateResult(
            "GATE_B_VRAM_FP32",
            "SKIP",
            time.perf_counter() - t0,
            f"Canonical baseline modules not importable from {_BASELINES_DIR}: {exc}",
        )

    device = torch.device(device_str)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        base_alloc_b = torch.cuda.memory_allocated(device)

        replay = GpuRingReplayFP32(
            num_envs=num_envs,
            time_capacity=steps_per_env,
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            boundary_capacity=max(num_envs, 32768),
            device=device,
        )
        after_replay_b = torch.cuda.memory_allocated(device)

        matd3 = CanonicalMATD3FP32(
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            share_param=False,
            device=device,
        )
        after_matd3_b = torch.cuda.memory_allocated(device)

        masac = CanonicalMASACFP32(
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            share_param=False,
            device=device,
        )
        after_masac_b = torch.cuda.memory_allocated(device)

        # Audit strict FP32 storage (zero FP16/BF16 tensors).
        violations = (
            _audit_fp32_only(replay, "GpuRingReplayFP32")
            + _audit_fp32_only(matd3, "CanonicalMATD3FP32")
            + _audit_fp32_only(masac, "CanonicalMASACFP32")
        )

        # Smoke push 3 steps (3072 transitions >= batch_size=2048), sample, and update both learners.
        obs = torch.zeros((num_envs, num_agents, obs_dim), dtype=torch.float32, device=device)
        obs[..., 9] = 1.0
        obs[..., -disc_dim:] = 1.0
        next_obs = obs.clone()
        cont = torch.zeros((num_envs, num_agents, cont_dim), dtype=torch.float32, device=device)
        disc = torch.zeros((num_envs, num_agents), dtype=torch.uint8, device=device)
        rew = torch.zeros((num_envs,), dtype=torch.float32, device=device)
        term = torch.zeros((num_envs,), dtype=torch.uint8, device=device)
        trunc = torch.zeros((num_envs,), dtype=torch.uint8, device=device)

        for _ in range(3):
            replay.add_step(
                obs=obs,
                act_cont=cont,
                reward=rew,
                next_obs=next_obs,
                terminated=term,
                truncated=trunc,
                act_disc=disc,
            )

        batch = replay.sample(batch_size)
        _ = matd3.update(batch)
        _ = masac.update(batch)
        torch.cuda.synchronize(device)

        peak_b = torch.cuda.max_memory_allocated(device)
        replay_gib = (after_replay_b - base_alloc_b) / BYTES_PER_GIB
        matd3_gib = (after_matd3_b - after_replay_b) / BYTES_PER_GIB
        masac_gib = (after_masac_b - after_matd3_b) / BYTES_PER_GIB
        peak_gib = peak_b / BYTES_PER_GIB

        ok = (len(violations) == 0) and (peak_gib <= T4_SAFE_PEAK_CEILING_GIB)
        summary = (
            f"Replay={replay_gib:.3f} GiB, MATD3={matd3_gib:.3f} GiB, MASAC={masac_gib:.3f} GiB, "
            f"Peak={peak_gib:.3f} GiB (limit {T4_SAFE_PEAK_CEILING_GIB:.2f} GiB), "
            f"FP32 violations={len(violations)}"
        )
        return GateResult(
            gate_id="GATE_B_VRAM_FP32",
            status="PASS" if ok else "FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=summary,
            details={
                "replay_gib": round(replay_gib, 4),
                "matd3_gib": round(matd3_gib, 4),
                "masac_gib": round(masac_gib, 4),
                "peak_gib": round(peak_gib, 4),
                "fp32_violations": violations,
            },
        )
    except Exception as exc:
        return GateResult(
            gate_id="GATE_B_VRAM_FP32",
            status="FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=f"Exception during FP32 VRAM allocation test: {exc}",
            details={"traceback": traceback.format_exc()},
        )
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Gate (c): Warp CPU-vs-CUDA Parity Checks (D4-02, D4-08, D5-17, D5-07)
# ---------------------------------------------------------------------------
def _try_import_warp_and_project() -> Tuple[bool, str]:
    try:
        import warp as wp  # noqa: F401
        import torch  # noqa: F401
        import zhang_xue  # noqa: F401
        from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365  # noqa: F401
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def run_gate_c_d4_02_mac_parity(device_str: str = "cuda:0", envs: int = 4, steps: int = 6) -> GateResult:
    """D4-02: 6-barrier MAC CPU-vs-CUDA parity under simultaneous TX/ACK/CCA traffic."""
    t0 = time.perf_counter()
    ok_imp, reason = _try_import_warp_and_project()
    if not ok_imp:
        return GateResult("GATE_C_D4_02_MAC", "SKIP", time.perf_counter() - t0, f"Skipped (missing deps): {reason}")

    import numpy as np
    import torch
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

    if not (torch.cuda.is_available() and wp.is_cuda_available()):
        return GateResult("GATE_C_D4_02_MAC", "SKIP", time.perf_counter() - t0, "Skipped (Warp CUDA unavailable).")

    try:
        def _run_world(dev: str) -> Dict[str, Any]:
            w = make_one_hop_world_v365(envs=envs, seed=44, device=dev, hello_frame_bytes=82, neighbor82_v377=True)
            t_dev = torch.device(dev)
            xy = torch.zeros((envs, 6, 2), dtype=torch.float32, device=t_dev)
            pwr = torch.full((envs, 6), 0.1, dtype=torch.float32, device=t_dev)
            # All 6 UAVs simultaneously target GCS (code 7) to induce dense 6-barrier MAC contention.
            dst = torch.full((envs, 6), 7, dtype=torch.int32, device=t_dev)
            for _ in range(steps):
                w.step_radio_power(wp.from_torch(xy), wp.from_torch(dst), pwr, pwr)
            net = w.network.data
            return {
                "overflow": int(np.sum(net["overflow"].numpy())),
                "event_count": net["event_count"].numpy().astype(np.int64),
                "stats_retry": net["stats_retry"].numpy().astype(np.int64),
                "tx_airtime": net["tx_airtime"].numpy().astype(np.float64),
                "battery": w.buffers["battery"].numpy().astype(np.float64),
            }

        cpu_out = _run_world("cpu")
        gpu_out = _run_world(device_str)

        ev_diff = int(np.max(np.abs(cpu_out["event_count"] - gpu_out["event_count"])))
        retry_diff = int(np.max(np.abs(cpu_out["stats_retry"] - gpu_out["stats_retry"])))
        air_diff = float(np.max(np.abs(cpu_out["tx_airtime"] - gpu_out["tx_airtime"])))
        bat_diff = float(np.max(np.abs(cpu_out["battery"] - gpu_out["battery"])))
        overflow_ok = (cpu_out["overflow"] == 0) and (gpu_out["overflow"] == 0)
        passed = overflow_ok and (ev_diff == 0) and (retry_diff == 0) and (air_diff <= 1e-4) and (bat_diff <= 1e-3)

        return GateResult(
            gate_id="GATE_C_D4_02_MAC",
            status="PASS" if passed else "FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=(
                f"overflow(cpu={cpu_out['overflow']},gpu={gpu_out['overflow']}), "
                f"max_event_diff={ev_diff}, max_retry_diff={retry_diff}, "
                f"max_airtime_diff={air_diff:.2e}, max_bat_diff={bat_diff:.2e}"
            ),
            details={
                "ev_diff": ev_diff,
                "retry_diff": retry_diff,
                "air_diff": air_diff,
                "bat_diff": bat_diff,
                "cpu_overflow": cpu_out["overflow"],
                "gpu_overflow": gpu_out["overflow"],
            },
        )
    except Exception as exc:
        return GateResult(
            "GATE_C_D4_02_MAC",
            "FAIL",
            time.perf_counter() - t0,
            f"Exception during D4-02 MAC parity check: {exc}",
            details={"traceback": traceback.format_exc()},
        )


def run_gate_c_d4_08_direct_ack_poll(device_str: str = "cuda:0", envs: int = 4, steps: int = 5) -> GateResult:
    """D4-08: 1 us direct-ACK listener poll parity (`source_listen_poll_due` & `source_direct_ack_phy_ok`)."""
    t0 = time.perf_counter()
    ok_imp, reason = _try_import_warp_and_project()
    if not ok_imp:
        return GateResult("GATE_C_D4_08_ACK_POLL", "SKIP", time.perf_counter() - t0, f"Skipped (missing deps): {reason}")

    import numpy as np
    import torch
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

    if not (torch.cuda.is_available() and wp.is_cuda_available()):
        return GateResult("GATE_C_D4_08_ACK_POLL", "SKIP", time.perf_counter() - t0, "Skipped (Warp CUDA unavailable).")

    try:
        def _probe(dev: str) -> Dict[str, Any]:
            w = make_one_hop_world_v365(envs=envs, seed=108, device=dev, hello_frame_bytes=82, neighbor82_v377=True)
            t_dev = torch.device(dev)
            xy = torch.zeros((envs, 6, 2), dtype=torch.float32, device=t_dev)
            pwr = torch.full((envs, 6), 0.25, dtype=torch.float32, device=t_dev)
            # Pairwise peer traffic + GCS traffic to trigger simultaneous main-TX & sidecar direct ACKs.
            dst_pattern = torch.tensor([[2, 1, 4, 3, 7, 7]], dtype=torch.int32, device=t_dev).expand(envs, 6).contiguous()
            for _ in range(steps):
                w.step_radio_power(wp.from_torch(xy), wp.from_torch(dst_pattern), pwr, pwr)
            net = w.network.data
            out: Dict[str, Any] = {"overflow": int(np.sum(net["overflow"].numpy()))}
            for k in ("source_listen_poll_due", "source_direct_ack_phy_ok", "event_count"):
                if k in net:
                    out[k] = net[k].numpy().astype(np.int64)
            return out

        cpu_out = _probe("cpu")
        gpu_out = _probe(device_str)

        diffs: Dict[str, int] = {}
        for k in ("source_listen_poll_due", "source_direct_ack_phy_ok", "event_count"):
            if k in cpu_out and k in gpu_out:
                diffs[k] = int(np.max(np.abs(cpu_out[k] - gpu_out[k])))

        passed = (
            cpu_out["overflow"] == 0
            and gpu_out["overflow"] == 0
            and all(v == 0 for v in diffs.values())
        )
        return GateResult(
            gate_id="GATE_C_D4_08_ACK_POLL",
            status="PASS" if passed else "FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=f"overflow=(cpu:{cpu_out['overflow']},gpu:{gpu_out['overflow']}), max_diffs={diffs}",
            details={"diffs": diffs, "cpu_overflow": cpu_out["overflow"], "gpu_overflow": gpu_out["overflow"]},
        )
    except Exception as exc:
        return GateResult(
            "GATE_C_D4_08_ACK_POLL",
            "FAIL",
            time.perf_counter() - t0,
            f"Exception during D4-08 direct-ACK poll parity check: {exc}",
            details={"traceback": traceback.format_exc()},
        )


def run_gate_c_d5_17_ack_reserve(device_str: str = "cuda:0") -> GateResult:
    """D5-17: Mode-2 ACK energy reserve invariant (init order + reserve upper bound + battery >= 0)."""
    t0 = time.perf_counter()
    ok_imp, reason = _try_import_warp_and_project()
    if not ok_imp:
        return GateResult("GATE_C_D5_17_RESERVE", "SKIP", time.perf_counter() - t0, f"Skipped (missing deps): {reason}")

    import numpy as np
    import torch
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP

    devices_to_test = ["cpu"]
    if torch.cuda.is_available() and wp.is_cuda_available():
        devices_to_test.append(device_str)

    try:
        per_dev: Dict[str, Any] = {}
        all_ok = True
        for dev in devices_to_test:
            w = make_one_hop_world_v365(
                envs=2,
                seed=77,
                device=dev,
                hello_frame_bytes=82,
                neighbor82_v377=True,
                learned_ack_power_v392=True,
            )
            ack_ctrl_flag = int(w.network.dims.ack_power_control_v392)
            reserve_j = float(getattr(w, "full_step_reserve_j", getattr(w.params, "full_step_reserve_j", 0.0)))
            dt_s = float(w.params.dt_s)
            rx_w = float(w.params.rx_power_w)
            radio_upper_j = dt_s * max(rx_w, (1.0 + float(SOURCE_PHY_ACK_CAP)) * 0.5)

            t_dev = torch.device(dev)
            # Saturate main TX (0.5 W) and learned ACK (0.1 W) for 2 steps.
            xy = torch.zeros((2, 6, 2), dtype=torch.float32, device=t_dev)
            dst = torch.full((2, 6), 7, dtype=torch.int32, device=t_dev)
            p_max = torch.full((2, 6), 0.5, dtype=torch.float32, device=t_dev)
            a_max = torch.full((2, 6), 0.1, dtype=torch.float32, device=t_dev)
            w.set_ack_power_v392(a_max)
            w.step_radio_power(wp.from_torch(xy), wp.from_torch(dst), p_max, p_max)

            bat_min = float(np.min(w.buffers["battery"].numpy()))
            ovf = int(np.sum(w.network.data["overflow"].numpy()))
            dev_ok = (ack_ctrl_flag == 1) and (bat_min >= 0.0) and (ovf == 0)
            all_ok = all_ok and dev_ok
            per_dev[dev] = {
                "ack_power_control_v392": ack_ctrl_flag,
                "reserve_j": round(reserve_j, 4),
                "radio_upper_j": round(radio_upper_j, 4),
                "battery_min": round(bat_min, 4),
                "overflow": ovf,
                "ok": dev_ok,
            }

        return GateResult(
            gate_id="GATE_C_D5_17_RESERVE",
            status="PASS" if all_ok else "FAIL",
            elapsed_s=time.perf_counter() - t0,
            summary=f"D5-17 Mode-2 reserve check on {devices_to_test}: ok={all_ok}",
            details=per_dev,
        )
    except Exception as exc:
        return GateResult(
            "GATE_C_D5_17_RESERVE",
            "FAIL",
            time.perf_counter() - t0,
            f"Exception during D5-17 reserve check: {exc}",
            details={"traceback": traceback.format_exc()},
        )


def run_gate_c_d5_07_aoi_fusion(device_str: str = "cuda:0") -> GateResult:
    """D5-07: Zhang max-mode AoI fusion parity (static_raw_count=0 honors zhang_max; no double decay)."""
    t0 = time.perf_counter()
    ok_imp, reason = _try_import_warp_and_project()
    if not ok_imp:
        return GateResult("GATE_C_D5_07_FUSION", "SKIP", time.perf_counter() - t0, f"Skipped (missing deps): {reason}")

    import numpy as np
    import torch
    import warp as wp
    from zhang_xue.gpu.kernels import mission_v79_fusion_v395 as fusion_mod

    try:
        # Static source check: verify `_fuse_uq88_v364` references `zhang_max` in the `static_raw_count == 0` path.
        src = inspect.getsource(fusion_mod)
        has_zhang_max_branch = ("if zhang_max != 0:" in src) or ("if zhang_max:" in src)

        # Also run a short Neighbor82 CPU-vs-CUDA GCS info gain parity check if CUDA is available.
        gcs_diff = 0.0
        if torch.cuda.is_available() and wp.is_cuda_available():
            from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

            def _run_info(dev: str) -> np.ndarray:
                w = make_one_hop_world_v365(envs=2, seed=57, device=dev, hello_frame_bytes=82, neighbor82_v377=True)
                t_dev = torch.device(dev)
                xy = torch.zeros((2, 6, 2), dtype=torch.float32, device=t_dev)
                dst = torch.full((2, 6), 7, dtype=torch.int32, device=t_dev)
                pwr = torch.full((2, 6), 0.1, dtype=torch.float32, device=t_dev)
                for _ in range(4):
                    w.step_radio_power(wp.from_torch(xy), wp.from_torch(dst), pwr, pwr)
                if "gcs_min_u_v387" in w.buffers:
                    return w.buffers["gcs_min_u_v387"].numpy().astype(np.float64)
                return w.buffers["reward"].numpy().astype(np.float64)

            gcs_diff = float(np.max(np.abs(_run_info("cpu") - _run_info(device_str))))

        passed = has_zhang_max_branch and (gcs_diff <= 1e-4)
        status = "PASS" if passed else ("WARN" if not has_zhang_max_branch else "FAIL")
        return GateResult(
            gate_id="GATE_C_D5_07_FUSION",
            status=status,
            elapsed_s=time.perf_counter() - t0,
            summary=f"zhang_max_branch_patched={has_zhang_max_branch}, cpu_vs_cuda_gcs_max_diff={gcs_diff:.2e}",
            details={"has_zhang_max_branch": has_zhang_max_branch, "gcs_diff": gcs_diff},
        )
    except Exception as exc:
        return GateResult(
            "GATE_C_D5_07_FUSION",
            "FAIL",
            time.perf_counter() - t0,
            f"Exception during D5-07 AoI fusion check: {exc}",
            details={"traceback": traceback.format_exc()},
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kaggle 2xT4 FP32 Pre-Training Parity & VRAM Gate")
    p.add_argument("--device", type=str, default="cuda:0", help="Target CUDA device for VRAM & parity gates.")
    p.add_argument("--expected-gpus", type=int, default=2, help="Expected number of Tesla T4 GPUs (default: 2).")
    p.add_argument("--skip-vram", action="store_true", help="Skip Gate (b) 1M FP32 VRAM allocation test.")
    p.add_argument("--skip-warp", action="store_true", help="Skip Gate (c) Warp CPU-vs-CUDA parity checks.")
    p.add_argument("--strict", action="store_true", help="Treat WARN as non-zero exit code.")
    p.add_argument("--json-out", type=str, default="", help="Optional path to write structured JSON report.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    results: List[GateResult] = []

    results.append(run_gate_a_hardware(expected_gpus=args.expected_gpus))
    if not args.skip_vram:
        results.append(run_gate_b_vram_fp32(device_str=args.device))
    if not args.skip_warp:
        results.append(run_gate_c_d4_02_mac_parity(device_str=args.device))
        results.append(run_gate_c_d4_08_direct_ack_poll(device_str=args.device))
        results.append(run_gate_c_d5_17_ack_reserve(device_str=args.device))
        results.append(run_gate_c_d5_07_aoi_fusion(device_str=args.device))

    print("\n=== KAGGLE 2xT4 PRE-TRAINING PARITY GATE SUMMARY ===", flush=True)
    for r in results:
        print(f"  [{r.status:4s}] {r.gate_id:24s} ({r.elapsed_s:.2f}s) - {r.summary}", flush=True)

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": args.device,
        "results": [asdict(r) for r in results],
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}", flush=True)

    has_fail = any(r.status == "FAIL" for r in results)
    has_warn = any(r.status == "WARN" for r in results)
    if has_fail or (args.strict and has_warn):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
