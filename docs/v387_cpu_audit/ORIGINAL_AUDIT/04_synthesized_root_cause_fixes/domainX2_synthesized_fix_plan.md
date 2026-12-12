# KẾ HOẠCH HỢP NHẤT SỬA LỖI TẬN GỐC (PHASE 4 DUAL-FIX SYNTHESIZER) — V386 DOMAIN X2

> **Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing
> **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX2_arbiter.md`
> **Tổng hợp từ:** `domainX2_fixA.md` (Fix Architect A) + `domainX2_fixB.md` (Fix Architect B) + đối chiếu trực tiếp mã nguồn V386 (`READ-ONLY`)
> **Độ phủ:** **27/27** vấn đề đã xác nhận (`X2-C01` .. `X2-C27`), phân tách rạch ròi:
> - **Nhóm 1 — `CODE_BUG` (24 vấn đề):** Bắt buộc vá tận gốc, không silent fallback, không band-aid.
> - **Nhóm 2 — `RESEARCH_DESIGN` (3 vấn đề):** `X2-C05`, `X2-C09`, `X2-C13` — giữ nguyên hành vi mặc định của bài báo V386, bổ sung **Ablation Flag / Config Switch** + kiểm định thực nghiệm trước khi đổi mặc định.
> - **Loại trừ tuyệt đối (3 `ARBITER_REJECTED` — KHÔNG sửa):** `X2-R01` (`neighbor82_production_metrics` trong `metrics_v313.py`), `X2-R02` (`precision.py` nhánh `count["applied"] += 1`), `X2-R03` (`canonical_continuous.py` đã có `alive` mask và `MaskedAdamV383`).

---

## 1. BẢNG PHÂN GIẢI XUNG ĐỘT A vs. B & PHÂN LOẠI (27/27 VẤN ĐỀ)

| Mã lỗi | Nhóm | Mức độ | Reachability | So sánh Fix A vs. Fix B & Quyết định hợp nhất | Wave |
|---|---|---|---|---|---|
| `X2-C01` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Cả hai bỏ kẹp sớm `np.maximum(0., prop)` và bảo toàn `orphan_tx` khi `tx_nom == 0`. **Hợp nhất A+B:** trả `flight_j = float(prop.sum())`, bắt thêm `prop_sum < -1e-3` ngay trong ledger (B) + cộng `residual_tx` vào `aa` (A+B). | Wave 0 |
| `X2-C02` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | Đồng thuận đọc `pa_efficiency` (A thêm `getattr(world, 'pa_slope', 1.0/pa_eff)`) và xóa import chết L24 ở `train_one_hop_power_v365.py`. **Chọn A** (hỗ trợ cả `pa_slope` lẫn `pa_efficiency`). | Wave 2 |
| `X2-C03` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Cả hai tách `counts = state.setdefault('counts', {})` trước phép gán. **Chọn B cho logic backfill** (`k != 'target_coverage'`) để không bịa mẫu số cho `target_coverage` trên legacy state thiếu `'counts'`. | Wave 0 |
| `X2-C04` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | Đồng thuận duyệt qua tuple 5 khóa chuẩn `METRIC_KEYS` trong `episode_summary()`. **Hợp nhất A+B:** khóa `mean_target_coverage` luôn hiện diện (bằng `None` nếu `count == 0`). | Wave 2 |
| `X2-C05` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | **Giữ mặc định V386 (`rx_only_v386`)**, thêm switch `idle_baseline_mode: "rx_only_v386" | "full_dt_marginal"` + guard schema `v380_neighbor82_schema.py` (`idle_power_w <= rx_power_w`, chặn `idle_power_w > pa_dc_w` ở chế độ marginal trừ phi `allow_super_idle=True`). | Wave 2 |
| `X2-C06` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Đồng thuận hoàn toàn: snapshot `read_neighbor82_gcs_metrics_v381(world.network)` ở `t == end_step - 1` **trước** `world.auto_reset_gpu()` (không sửa `metrics_v313`). | Wave 0 |
| `X2-C07` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Đồng thuận: chia `power_*_sum` theo `active_uav_steps` (lưu trong checkpoint), nhân `dt_s` vào `active_uav_seconds`, cập nhật `next_obs` & `prior_*` theo `battery_post > 0`. **Hợp nhất A+B** vào `one_hop_step_utils_v386.py`. | Wave 0 |
| `X2-C08` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | **XUNG ĐỘT LỚN:** A giữ canon ABI `[0.025, 0.5] W` cho cả obs và critic/replay; B đổi ngược critic/replay/`one_hop_action_units_v383.py` sang `[0.025, max_learned_power_w]`. **Chọn A** để không vỡ ABI `fixed_hello/fixed_data` và checkpoint V371–V383 + đặt `init_prior_w = min(POWER_REF, max_learned_power_w)`. | Wave 0 |
| `X2-C09` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | **Tách 2 phần:** (1) `CODE_BUG`: bỏ gọi thừa `model.act()` khi `in_warmup=True` và bỏ dead code `* 0.`; (2) `RESEARCH_DESIGN`: giữ mặc định `"legacy_square_clip"`, thêm switch `warmup_xy_sampling="legacy_square_clip" | "polar_uniform_disk"`. | Wave 2 |
| `X2-C10` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Đồng thuận: single-device CUDA RNG (+ fallback `torch_cuda_all`), tránh `uint32` NumPy (`list`/`int64` -> `uint32`), kiểm tra `isfinite` + atomic save, `random.seed(seed)`, check tập con bắt buộc của Warp. **Hợp nhất A+B** trong `rng_state_v386.py`. | Wave 0 |
| `X2-C11` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | Đồng thuận: thêm `'replay_capacity'` vào `operational` của `one_hop_cli_v383.py` và kiểm tra `peek_checkpoint_next_step >= end_step` trước khi cấp phát `JointTensorReplayV383` (~2.31 GB). | Wave 2 |
| `X2-C12` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | Cả hai thêm logit reg và chặn `actor_loss = None` + bỏ qua Polyak `target_actors` khi `optimized_actors == 0`. **Hợp nhất A+B:** dùng mean-centered logit reg trên hành động hợp lệ (`mask_i`) và hàng sống (`active_i`) để bất biến dịch chuyển softmax. | Wave 0 |
| `X2-C13` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | Đồng thuận giữ mặc định `share_team_critic: bool = False`, `epsilon_end: float | None = None`, mở cờ ablation `share_team_critic=True` (1 cặp twin critic) và `linear_epsilon_schedule` trong `one_hop_step_utils_v386.py`. | Wave 2 |
| `X2-C14` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | Đồng thuận: giữ `last < 0 or s.now[e] < last`, bỏ `s.now[e] - last >= ROUTE_TTL_US`, dùng duy nhất `s.route_expiry[e, u, neighbor] <= s.now[e]` đồng bộ với Warp MAC. | Wave 2 |
| `X2-C15` | `CODE_BUG` | `CRITICAL` | `SHARED_CORE` | Đồng thuận mask dead UAV ở `_sample()`, `actor_loss`, `hd/td`. **Chọn clamp A `[-10.0, 5.0]`** cho `log_alpha_*` (an toàn FP16, `exp(5)≈148.4` thay vì `22026`) + bỏ qua actor/alpha step nếu `active` rỗng. | Wave 0 |
| `X2-C16` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | Cả hai đóng băng BN trên lượt phụ và `copy_` BN buffers sang target. **Chọn A (`freeze_bn_stats`)** giữ nguyên chữ ký `DeterministicActor.forward` + giảm LOC `matd3/learner.py`. | Wave 1 |
| `X2-C17` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | Đồng thuận: `canonical_continuous` (và `joint_action`) đặt kênh RF chết/`SILENT` về `-1.0` (`25 mW`), `MATD3.update_actor` dùng `masked_mean(..., active_i)` và bỏ qua nếu `n_act == 0`. | Wave 1 |
| `X2-C18` | `CODE_BUG` | `MEDIUM` | `SHARED_CORE` | **Hợp nhất A+B:** khóa theo `(group_idx, param_idx)` + ownership check (`ValueError` nếu param ngoại lai) (A), `step(masks=...)` + `finally: self._pending_masks.clear()`, và tuần tự hóa `pending_masks` trong `state_dict()` (B). | Wave 2 |
| `X2-C19` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | **Chọn A (`last_applied[group]` đặt trực tiếp trong `if/else`)** thay vì suy diễn `scale_after >= scale_before` (B); gate `updates`, `actor_updates`, `update_targets()`, `alpha_step`, `critic_gradient_clipped`. | Wave 1 |
| `X2-C20` | `CODE_BUG` | `LOW` | `SHARED_CORE` | Đồng thuận `MIN_GRAD_SCALE = 1.0`. **Chọn A** thêm fail-fast `FloatingPointError` nếu đã chạm sàn `1.0` mà vẫn tràn (giữ nguyên nhánh `applied += 1` theo `X2-R02`). | Wave 2 |
| `X2-C21` | `CODE_BUG` | `LOW` | `SHARED_CORE` | Đồng thuận bật `UAV_HYBRID_PINNED_STAGING="1"` mặc định trên CUDA và thống nhất tham số `replace: bool = True` trên cả `HybridMeasuredReplay` và `JointTensorReplayV383`. | Wave 2 |
| `X2-C22` | `CODE_BUG` | `MEDIUM` | `SHARED_CORE` | **Chọn B cho đường FP32 `log_probs` + `valid_mask`** (tránh mất độ phân giải FP16 khi `probs == 0`) + switch `target_discrete_mode: "deterministic" | "gumbel" = "deterministic"`. | Wave 1 |
| `X2-C23` | `CODE_BUG` | `LOW` | `SHARED_CORE` | Đồng thuận cấm `masac.actor_batch_norm=True` trong `LearnerConfig.validate()` + kiểm tra kiểu `bool` cho `actor_batch_norm`. | Wave 2 |
| `X2-C24` | `CODE_BUG` | `LOW` | `SHARED_CORE` | Đồng thuận đổi mặc định `HybridMeasuredReplay.state_dict(*, copy: bool = True)` và dùng `rng_state_v386.py` trong `checkpoints.py`. | Wave 2 |
| `X2-C25` | `CODE_BUG` | `HIGH` | `LEGACY` | Đồng thuận vá `vanilla.py` và `vanilla_masac.py`: `alive` mask, chiếu đĩa XY, `error_if_nonfinite=True`, `MaskedAdamV383` cho `alpha_d_opt` + clamp `[-10.0, 5.0]`, `GPUHybridReplayBuffer` dùng `float32`, và cờ `per_agent_actor_update: bool = True` (không sửa `canonical_continuous.py` theo `X2-R03`). | Wave 1 |
| `X2-C26` | `CODE_BUG` | `MEDIUM` | `LEGACY` | Đồng thuận đồng bộ `train_joint_radio_v345.py`: bỏ trần `steps <= 1000`, RF chết `-1.0`, dùng `funded_idle_baseline_v386`, `JointTensorReplayV383`, và chia `mean_p_*` theo `active_uav_steps`. | Wave 2 |
| `X2-C27` | `CODE_BUG` | `LOW` | `LEGACY` | Đồng thuận gỡ trần `steps <= 1000` (tối thiểu `>= 2`), forward `learning_starts_transitions`, `replay_capacity`, `checkpoint_*`, `resume_path`, `stop_after_steps` trong `train_localobs_v376.py`. | Wave 2 |

---

## 2. KIẾN TRÚC TÁCH MODULE & NGÂN SÁCH `<= 500 LOC/FILE`

Đo đạc trực tiếp trên `V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE` cho thấy `train_one_hop_power_v365.py` (481 LOC), `masac/learner.py` (468 LOC), và `matd3/learner.py` (464 LOC) đang sát trần `500 LOC`. Ta tách **3 module helper thuần túy**:

| File | LOC V386 | Hành động | LOC dự kiến sau vá | Trạng thái (`<= 500`) |
|---|---:|---|---:|---|
| `scripts/gpu/train_one_hop_power_v365.py` | **481** | Rút helper sang `one_hop_step_utils_v386.py` + xóa import chết L24 + vá `C01,C06,C07,C08,C09,C10,C11,C13` | **~448** | ĐẠT (dư ~52 dòng) |
| `scripts/gpu/one_hop_step_utils_v386.py` *(mới)* | 0 | `sample_unit_disk_xy_v386`, `sample_warmup_actions_v386`, `next_prior_powers_v386`, `peek_checkpoint_next_step`, `linear_epsilon_schedule` | **~115** | ĐẠT |
| `uav_network/algorithms/core/rng_state_v386.py` *(mới)* | 0 | `capture_rng_state_v386`, `restore_rng_state_v386` (single-device CUDA + fallback `torch_cuda_all`, không dùng `torch.from_numpy(uint32)`) | **~55** | ĐẠT |
| `uav_network/algorithms/core/learner_update_utils_v386.py` *(mới)* | 0 | `masked_mean`, `force_dead_discrete_silent`, `freeze_bn_stats`, `sync_target_module`, `relaxed_destination_from_log_probs` | **~78** | ĐẠT |
| `uav_network/algorithms/masac/learner.py` | **468** | Dùng `learner_update_utils_v386.py` + vá `C15, C19` | **~476** | ĐẠT (dư ~24 dòng) |
| `uav_network/algorithms/matd3/learner.py` | **464** | Dùng `learner_update_utils_v386.py` + vá `C16, C17, C19, C22` | **~472** | ĐẠT (dư ~28 dòng) |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | Vá `C01, C02, C05` | **~84** | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 42 | Vá `C03, C04` | **~56** | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | Vá `C10` (dùng `rng_state_v386.py`) | **~102** | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | Vá `C11` | **~180** | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 227 | Vá `C14` | **~226** | ĐẠT |
| `scripts/gpu/v380_neighbor82_schema.py` | 100 | Vá `C05` | **~110** | ĐẠT |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | Vá `C08, C26` | **~308** | ĐẠT |
| `scripts/gpu/train_localobs_v376.py` | 101 | Vá `C27` | **~132** | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | Vá `C09, C12, C13` | **~390** | ĐẠT |
| `uav_network/algorithms/baselines/vanilla.py` | 379 | Vá `C25` | **~425** | ĐẠT |
| `uav_network/algorithms/baselines/vanilla_masac.py` | 208 | Vá `C25` | **~246** | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | Vá `C16, C22` (`RolloutBatchNorm1d._freeze_stats` + `forward_with_log_probs`) | **~268** | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | Vá `C17` | **~42** | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | Vá `C19, C20` | **~252** | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | Vá `C18` | **~82** | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | Vá `C21, C24` | **~272** | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | Vá `C21` | **~74** | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | Vá `C24` (dùng `rng_state_v386.py`) | **~86** | ĐẠT |
| `uav_network/algorithms/configuration/schema.py` | 178 | Vá `C23` | **~182** | ĐẠT |

---

## 3. LỘ TRÌNH WAVE 0 — CHẶN HỎNG HỌC, NaN, CRASH & RÒ RỈ (8 `CODE_BUG`: `C15, C01, C03, C06, C07, C08, C10, C12`)

### Helper Wave 0A: `uav_network/algorithms/core/rng_state_v386.py` (~55 LOC)
```python
"""Safe cross-GPU-count, uint32-safe RNG state capture & restore (X2-C10, X2-C24)."""
from __future__ import annotations
import random
import numpy as np
import torch


def _cuda_idx(device: torch.device | str | None) -> int | None:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else None
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    return 0 if dev.index is None else int(dev.index)


def capture_rng_state_v386(device: torch.device | str | None = None) -> dict:
    alg, arr, pos, gauss, cached = np.random.get_state()
    idx = _cuda_idx(device)
    cuda_state = torch.cuda.get_rng_state(idx).cpu().clone() if idx is not None else None
    return {
        "torch": torch.random.get_rng_state().cpu().clone(),
        "cuda": cuda_state,
        "numpy": (alg, arr.astype(np.int64).tolist(), int(pos), int(gauss), float(cached)),
        "python": random.getstate(),
    }


def restore_rng_state_v386(saved: dict, device: torch.device | str | None = None) -> None:
    if saved.get("torch") is not None:
        torch.random.set_rng_state(saved["torch"].cpu().to(torch.uint8))
    if saved.get("numpy") is not None:
        alg, arr, pos, gauss, cached = saved["numpy"]
        np.random.set_state((alg, np.asarray(arr, dtype=np.uint32), pos, gauss, cached))
    if saved.get("python") is not None:
        random.setstate(saved["python"])
    idx = _cuda_idx(device)
    if idx is not None:
        c_state = saved.get("cuda")
        if c_state is None and saved.get("torch_cuda_all"):
            all_s = saved["torch_cuda_all"]
            c_state = all_s[idx] if idx < len(all_s) else all_s[0]
        if c_state is not None:
            torch.cuda.set_rng_state(c_state.cpu().to(torch.uint8), idx)
```

### Helper Wave 0B: `scripts/gpu/one_hop_step_utils_v386.py` (~115 LOC)
```python
"""Shared Neighbor82 rollout, warmup sampling, prior power, and checkpoint peek helpers."""
from __future__ import annotations
import math
from pathlib import Path
import torch
from scripts.gpu.one_hop_action_units_v383 import P_MIN


def sample_unit_disk_xy_v386(shape: tuple[int, ...], *, device, dtype=torch.float32) -> torch.Tensor:
    r = torch.sqrt(torch.rand(shape, device=device, dtype=dtype))
    theta = torch.rand(shape, device=device, dtype=dtype) * (2.0 * math.pi)
    return torch.stack((r * torch.cos(theta), r * torch.sin(theta)), dim=-1)


def sample_warmup_actions_v386(
    obs: torch.Tensor, model, *, warmup_xy_sampling: str = "legacy_square_clip"
) -> dict[str, torch.Tensor]:
    if warmup_xy_sampling not in ("legacy_square_clip", "polar_uniform_disk"):
        raise ValueError(f"Unknown warmup_xy_sampling: {warmup_xy_sampling}")
    envs, n_uavs = obs.shape[:2]
    dev = obs.device
    if warmup_xy_sampling == "polar_uniform_disk":
        xy = sample_unit_disk_xy_v386((envs, n_uavs), device=dev, dtype=torch.float32)
    else:
        xy = model._project_executed_xy(torch.rand((envs, n_uavs, 2), device=dev, dtype=torch.float32) * 2.0 - 1.0)
    extra = model.actor_policy_cont_dim - 2
    if extra > 0:
        radio = torch.rand((envs, n_uavs, extra), device=dev, dtype=torch.float32) * 2.0 - 1.0
        policy_cont = torch.cat((xy, radio), dim=-1)
    else:
        policy_cont = xy
    executed = model._policy_to_executed_cont(policy_cont)
    mask = (obs[..., -8:] > 0.5).to(torch.float32)
    probs = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    idx = torch.multinomial(probs.reshape(-1, 8), num_samples=1).reshape(envs, n_uavs)
    one_hot = torch.nn.functional.one_hot(idx, num_classes=8).to(torch.float32)
    return {"continuous": executed, "one_hot": one_hot, "recipient": idx}


def next_prior_powers_v386(
    h: torch.Tensor, d: torch.Tensor, done: torch.Tensor, active_post: torch.Tensor, *, init_prior_w: float
) -> tuple[torch.Tensor, torch.Tensor]:
    alive = active_post.to(device=h.device, dtype=torch.bool)
    done_col = done.to(device=h.device, dtype=torch.bool)[:, None]
    h_post = torch.where(alive, h, torch.full_like(h, P_MIN))
    d_post = torch.where(alive, d, torch.full_like(d, P_MIN))
    next_h = torch.where(done_col, torch.full_like(h, init_prior_w), h_post).detach()
    next_d = torch.where(done_col, torch.full_like(d, init_prior_w), d_post).detach()
    return h_post, d_post, next_h, next_d


def peek_checkpoint_next_step(path: Path) -> int:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return int(payload["progress"]["next_step"] if "progress" in payload else payload["next_step"])


def linear_epsilon_schedule(
    step: int, warmup_steps: int, eps_start: float, eps_end: float | None, decay_steps: int
) -> float:
    if eps_end is None or decay_steps <= 0 or step <= warmup_steps:
        return float(eps_start)
    frac = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    return float(eps_start + frac * (float(eps_end) - float(eps_start)))
```

### Helper Wave 0C/1: `uav_network/algorithms/core/learner_update_utils_v386.py` (~78 LOC)
```python
"""Shared learner masking, BN freeze, target sync, and FP32 Gumbel helpers (C15, C16, C17, C22)."""
from __future__ import annotations
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(device=values.device, dtype=values.dtype)
    denom = m.sum()
    if float(denom.item()) <= 0.0:
        return values.new_zeros(())
    return (values * m).sum() / denom


def force_dead_discrete_silent(
    probs: torch.Tensor, log_probs: torch.Tensor, active: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    silent = torch.zeros_like(probs)
    silent[..., 0] = 1.0
    m = active.to(device=probs.device, dtype=torch.bool)
    return torch.where(m.unsqueeze(-1), probs, silent), torch.where(m, log_probs, torch.zeros_like(log_probs))


@contextmanager
def freeze_bn_stats(module: nn.Module):
    bns = [m for m in module.modules() if hasattr(m, "_freeze_stats")]
    prev = [m._freeze_stats for m in bns]
    for m in bns:
        m._freeze_stats = True
    try:
        yield
    finally:
        for m, v in zip(bns, prev):
            m._freeze_stats = v


def sync_target_module(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.lerp_(sp.data, tau)
        for tb, sb in zip(target.buffers(), source.buffers()):
            tb.copy_(sb)


def relaxed_destination_from_log_probs(
    log_probs: torch.Tensor, valid_mask: torch.Tensor, *, tau: float = 1.0
) -> torch.Tensor:
    logits = log_probs.float().masked_fill(~valid_mask.to(device=log_probs.device, dtype=torch.bool), -1.0e9)
    return F.gumbel_softmax(logits, tau=float(tau), hard=True, dim=-1)
```

---

### `[X2-C15]` (`CRITICAL`, `CODE_BUG`, `SHARED_CORE`) — `MASAC` không mask UAV chết & thiếu clamp `log_alpha`
- **File:** `uav_network/algorithms/masac/learner.py` (L54–55, L91–109, L281–298, L378–434)
- **Hợp nhất A+B:**
  1. Trong `_sample()`: tách `active = observation[:, 9] > 0.5`; ép UAV chết sang `SILENT` (`[1, 0, ...]`), `log_probs = 0.0`, `log_pi_c = 0.0`, và `continuous` dùng `-1.0` cho kênh RF (`canonical_continuous`).
  2. Trong `update_actor()`: dùng `masked_mean(..., active_i)` cho `actor_loss`, `hc`, `hd`, `tc`, `td` (và `multi_opt = active_i * (valid_counts > 1)` cho `alpha_d`); nếu `not bool(active_i.any())`, bỏ qua cập nhật actor đó.
  3. Sau `alpha_step()` (khi `precision.was_applied("alpha")` là `True`): kẹp `log_alpha_continuous` và `log_alpha_discrete` về **`[-10.0, 5.0]`** (chọn biên an toàn FP16 của Fix A).

### `[X2-C01]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`, `NEW_IN_V386`) — Sổ cái năng lượng `decompose_step_energy_v386`
- **File:** `scripts/gpu/one_hop_energy_ledger_v386.py` (L37–53), `scripts/gpu/train_one_hop_power_v365.py` (L282–305)
- **Bản vá hợp nhất (A+B):**
```python
    hh, dd, aa = h * tx_scale, d * tx_scale, a * tx_scale
    # Bảo toàn lượng tx_funded vi mô (<= 1e-4 J) khi tx_nom == 0 để không rớt khỏi sổ cái
    orphan_tx = np.where(tx_nom <= 0.0, tx_funded, 0.0)
    aa = aa + orphan_tx
    post = w['battery'].numpy().astype(np.float64)
    retired = w['step_retired_writeoff_j'].numpy().astype(np.float64)
    drain = np.maximum(0., np.asarray(battery_pre, dtype=np.float64) - post)
    prop = drain - radio - retired
    prop_sum = float(prop.sum())
    if bool((prop < -2e-3).any()) or prop_sum < -1e-3 or bool(((radio + retired - drain) > 2e-3).any()):
        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}, sum_flight={prop_sum}')
    return dict(hello_j=float(hh.sum()), data_j=float(dd.sum()), ack_j=float(aa.sum()),
        listen_j=float(l.sum()), flight_j=prop_sum,
        drain_j=float(drain.sum()), retired_j=float(retired.sum()),
        radio_per_uav=radio, ack_us=ack_us, hu=hu, du=du, us=us,
        funded_radio_j=float(radio.sum()))
```

### `[X2-C03]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`, `REGRESSION_V386`) — Lỗi RHS-trước-LHS `KeyError: 'counts'` trên `episode_state` legacy
- **File:** `scripts/gpu/one_hop_episode_metrics_v383.py` (L6, L24–30)
- **Bản vá hợp nhất (A+B, ghép cùng `X2-C04`):**
```python
METRIC_KEYS = ('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')

def new_episode_state(envs):
    return dict(returns=[0.0]*envs, episodes=0, totals={}, counts={}, termination_reasons={}, recent=[])

# Trong capture_completed_episodes():
        prev_n = int(state['episodes'])
        counts = state.get('counts')
        if counts is None:
            # Backfill legacy state thiếu 'counts'; KHÔNG tự bịa mẫu số cho 'target_coverage'
            counts = {k: prev_n for k in state.get('totals', {}) if k != 'target_coverage'}
            state['counts'] = counts
        state['episodes'] += 1
        for key in METRIC_KEYS:
            if record[key] is not None:
                if key not in counts and key in state['totals'] and prev_n > 0 and key != 'target_coverage':
                    counts[key] = prev_n
                state['totals'][key] = state['totals'].get(key, 0.0) + record[key]
                counts[key] = counts.get(key, 0) + 1
```

### `[X2-C06]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`) — Snapshot `neighbor82_gcs_metrics` trước `auto_reset_gpu()`
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L201, L376–381, L446–450)
- **Bản vá hợp nhất (A+B):** Khởi tạo `final_gcs_metrics = None` trước vòng lặp; tại `t == end_step - 1`, nếu `neighbor82_v377` bật thì đọc `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)` **trước** `if bool(done.any()): world.auto_reset_gpu()`. Giữ nguyên `neighbor82_production_metrics` ở L450 (theo `X2-R01`).

### `[X2-C07]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`) — Active power mean, nhân `dt_s`, và `next_obs`/`prior_*` theo `battery_post > 0`
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L175, L261–270, L307–308, L382–383, L436–437)
- **Bản vá hợp nhất (A+B):**
  - Thêm `'active_uav_steps': 0` vào `sum_fields` (tự động lưu/resume trong checkpoint; nếu checkpoint cũ thiếu khóa, fallback `envs * 6 * start_step`).
  - Cộng `power_hello_sum += float(h[active].sum())`, `power_data_sum += float(d[active].sum())`, `sum_fields['active_uav_steps'] += int(active.sum())`; ở L436–437 chia cho `max(1, sum_fields['active_uav_steps'])`.
  - L307: `sum_fields['active_uav_seconds'] += float((battery_pre > 0).sum()) * float(world.params.dt_s)`.
  - L308 & L382–383: tính `active_post = torch.as_tensor(world.buffers['battery'].numpy() > 0.0)`, gọi `h_post, d_post, prior_hello, prior_data = next_prior_powers_v386(h, d, done, active_post, init_prior_w=init_prior_w)` từ `one_hop_step_utils_v386.py` và truyền `h_post, d_post` vào `hop_observation95_v365` cho `next_obs`.

### `[X2-C08]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`) — Thống nhất chuẩn hóa `prior_power` & kẹp `init_prior_w`
- **File:** `scripts/gpu/train_joint_radio_v345.py` (L30–40), `scripts/gpu/train_one_hop_power_v365.py` (L151–152, L382–383)
- **Quyết định xung đột (Chọn Fix A):** Giữ canon ABI `[0.025, 0.5] W` chung cho cả observation `prior_power` lẫn `executed[..., 2:4]` (không phá vỡ `fixed_hello`/`fixed_data` và checkpoint V371–V383).
```python
# scripts/gpu/train_joint_radio_v345.py:30-40
def _normalize_prior_power_v385(power, max_power_w: float = 0.5, *, action_space_max_w: float = 0.5):
    if (type(max_power_w) not in (int, float) or not np.isfinite(max_power_w)
            or not 0.025 <= max_power_w <= 0.5):
        raise ValueError('max_power_w power ceiling must be in [0.025,0.5] W')
    if not bool(torch.isfinite(power).all()):
        raise ValueError('Prior radio power must be finite')
    span_max = max(float(max_power_w), float(action_space_max_w))
    if span_max <= 0.025:
        return torch.zeros_like(power)
    return torch.clamp(2.0 * (power - 0.025) / (span_max - 0.025) - 1.0, -1.0, 1.0)

# scripts/gpu/train_one_hop_power_v365.py:151-152
init_prior_w = min(POWER_REF, float(max_learned_power_w))
prior_hello = torch.full((envs, 6), init_prior_w)
prior_data = prior_hello.clone()
```

### `[X2-C10]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`) — An toàn checkpoint `one_hop_checkpoint_v383.py` & `random.seed(seed)`
- **File:** `scripts/gpu/one_hop_checkpoint_v383.py` (L21–87), `scripts/gpu/train_one_hop_power_v365.py` (L132)
- **Bản vá hợp nhất (A+B):**
  - Thêm `random.seed(seed)` tại `train_one_hop_power_v365.py:132`.
  - Trong `one_hop_checkpoint_v383.py`: kiểm tra `torch.isfinite(t).all()` trên mọi tham số model trước khi ghi; lưu qua file tạm `.tmp` + `fsync` + `os.replace`; dùng `capture_rng_state_v386` / `restore_rng_state_v386` từ `rng_state_v386.py`; kiểm tra `missing = set(saved['world']) - set(arrays)` thay vì `!=` để dung thứ lazy scratch arrays mới.

### `[X2-C12]` (`HIGH`, `CODE_BUG`, `ACTIVE_NEIGHBOR82`) — `HybridMATD3V344` điều chuẩn discrete logits & bỏ qua target khi `optimized_actors == 0`
- **File:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (L280–335)
- **Bản vá hợp nhất (A+B):**
  - Thêm `discrete_reg_coef: float = 1e-3` vào `__init__`.
  - Tính **mean-centered** logit regularization trên các hành động hợp lệ (`mask_i`) và hàng sống (`active_i`):
    `valid_f = mask_i.float(); mean_v = (disc_logits * valid_f).sum(-1, keepdim=True) / valid_f.sum(-1, keepdim=True).clamp_min(1.0); reg_disc = (((disc_logits - mean_v) * valid_f).square().sum(-1) / valid_f.sum(-1).clamp_min(1.0) * active_i).sum() / active_i.sum().clamp_min(1.0)`.
  - Nếu `optimized_actors == 0`: đặt `result['actor_loss'] = None` và bọc vòng lặp Polyak `target_actors` trong `if optimized_actors > 0:`.

---

## 4. LỘ TRÌNH WAVE 1 — ĐÚNG THUẬT TOÁN & PARITY (5 `CODE_BUG`: `C16, C17, C19, C22, C25`)

### `[X2-C16]` (`HIGH`, `CODE_BUG`, `SHARED_CORE`) — Chống cập nhật kép `RolloutBatchNorm1d` & loại trễ double-EMA 15.86×
- **File:** `uav_network/algorithms/core/models.py` (L14–27), `uav_network/algorithms/matd3/learner.py` (L337–350, L428–448)
- **Quyết định hợp nhất (Chọn `freeze_bn_stats` của A + `sync_target_module` của B):**
  - Trong `models.py`: thêm `self._freeze_stats = False` trên `RolloutBatchNorm1d.__init__`, kiểm tra `if self.track_running_stats and (self._freeze_stats or not torch.is_grad_enabled()):` trong `forward()` (giữ nguyên chữ ký `DeterministicActor.forward` để không phá caller).
  - Trong `matd3/learner.py`: bọc `output_regularization` và `pre_tanh_penalty` trong `with freeze_bn_stats(self.actors):`; khi `update_targets()`, gọi `sync_target_module(target, source, tau)` để `lerp_` weights và `copy_` running buffers (`running_mean`, `running_var`, `num_batches_tracked`).

### `[X2-C17]` (`HIGH`, `CODE_BUG`, `SHARED_CORE`) — Kênh RF `-1.0` trong `canonical_continuous()` & loại gradient UAV chết trong `MATD3`
- **File:** `uav_network/algorithms/core/action_utils.py` (L20–26), `uav_network/algorithms/matd3/learner.py` (L109–143, L373–378)
- **Bản vá hợp nhất (A+B):**
```python
# uav_network/algorithms/core/action_utils.py
def canonical_continuous(continuous, observation, destination, *, learn_power=True):
    active = active_uav_mask(observation)
    motion = continuous[..., :-1] if learn_power else continuous
    motion = torch.where(active.unsqueeze(-1), motion, torch.zeros_like(motion))
    if not learn_power:
        return motion
    transmit = active & (destination > 0)
    power = torch.where(transmit.unsqueeze(-1), continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))
    return torch.cat((motion, power), dim=-1)
```
  - Trong `matd3/learner.py`: dùng `force_dead_discrete_silent` trên UAV chết, tính `q_loss_i = masked_mean(-q1_i, active_i)`, `reg_i = masked_mean(reg_row, active_i)`, `pen_i = masked_mean(pen_row, active_i)`, và bỏ qua bước `actor_opt` nếu `not bool(active_i.any())`.

### `[X2-C19]` (`HIGH`, `CODE_BUG`, `SHARED_CORE`) — Gate `updates`, `update_targets()`, `alpha_step` & `critic_gradient_clipped` khi AMP overflow
- **File:** `uav_network/algorithms/core/precision.py` (L138–160), `uav_network/algorithms/matd3/learner.py`, `uav_network/algorithms/masac/learner.py`
- **Quyết định hợp nhất (Chọn cờ `last_applied[group]` trực tiếp của A):**
```python
# uav_network/algorithms/core/precision.py
        # Trong __init__:
        self.last_applied: dict[str, bool] = {}

        # Trong step(..., group=...):
        if overflow:
            self.last_applied[group] = False
            ...
        else:
            self.last_applied[group] = True
            ...

    def was_applied(self, group: str) -> bool:
        return bool(self.last_applied.get(group, False))
```
  - Trong `MATD3` & `MASAC`: chỉ tăng `self.updates` khi `precision.was_applied("critic")`, chỉ tăng `self.actor_updates` khi `precision.was_applied("actor")`, chỉ chạy `alpha_step` khi `precision.was_applied("alpha")` (hoặc actor đã áp dụng), chỉ gọi `update_targets(update_critics=critic_applied, update_actors=actor_applied)` cho phần thực sự đã step, và tính `critic_gradient_clipped = float(critic_applied and math.isfinite(critic_grad) and grad_clip_mode != "none" and critic_grad > grad_clip_norm)`.

### `[X2-C22]` (`MEDIUM`, `CODE_BUG`, `SHARED_CORE`) — `_relaxed_destination` dùng FP32 `log_probs` + `valid_mask` tường minh & `target_actions` tất định
- **File:** `uav_network/algorithms/core/models.py` (L136–140), `uav_network/algorithms/matd3/learner.py` (L100–107, L155–175)
- **Quyết định hợp nhất (Chọn đường FP32 `log_probs` của B + switch của A+B):**
  - Trên `DeterministicActor` (`models.py`), thêm `forward_with_log_probs(obs, mask)` trả `(raw.tanh(), masked_log_probabilities(self.destination(hidden).float(), mask))`; `forward()` gọi lại hàm này rồi `.exp()`.
  - Khi `relaxed_discrete=True` trong `matd3/learner.py`, truyền `(log_probs, valid_mask)` trực tiếp vào `relaxed_destination_from_log_probs(log_probs, valid_mask, tau=1.0)` (tránh FP16 underflow `probs == 0`).
  - Trong `target_actions()`: mặc định chọn `argmax` tất định trên `log_probs.masked_fill(~valid_mask, -1.0e9)` (kèm switch `target_discrete_mode: Literal["deterministic", "gumbel"] = "deterministic"` nếu cần tái lập hành vi V386).

### `[X2-C25]` (`HIGH`, `CODE_BUG`, `LEGACY`) — Đồng bộ `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer`
- **File:** `uav_network/algorithms/baselines/vanilla.py`, `uav_network/algorithms/baselines/vanilla_masac.py`
- **Lưu ý `X2-R03`:** Tuyệt đối không sửa `canonical_continuous.py` (đã có `alive` mask và `MaskedAdamV383`).
- **Bản vá hợp nhất (A+B):**
  1. `GPUHybridReplayBuffer.__init__`: đổi mặc định `storage_dtype: torch.dtype = torch.float32` cho `obs` / `state`.
  2. Áp dụng `alive = obs[..., 9] > 0.5` cho `actor_loss`, `alpha_loss`, `hd`/`td`, chiếu đĩa đơn vị XY `xy / norm.clamp_min(1.0)`, ép kênh RF UAV chết về `-1.0`, và bật `error_if_nonfinite=True` trong `clip_grad_norm_`.
  3. Trong `VanillaMASAC`: đổi `self.alpha_d_opt` sang `MaskedAdamV383` (đóng băng `log_alpha_d` khi `multi_opt == 0`) và clamp `log_alpha_*` về `[-10.0, 5.0]`.
  4. Trong `VanillaMATD3`: thêm cờ `per_agent_actor_update: bool = True` (mặc định cập nhật đúng từng agent $i$ trong khi giữ hành động replay của $j \ne i$).

---

## 5. LỘ TRÌNH WAVE 2 — ABLATION (`RESEARCH_DESIGN`), STABILITY, REPLAY & LEGACY (14 Vấn Đề)

### Nhóm A — 11 `CODE_BUG` Wave 2 (`C02, C04, C11, C14, C18, C20, C21, C23, C24, C26, C27`)

- **`[X2-C02]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`, `NEW_IN_V386`) — Đọc `pa_efficiency` từ `world` & xóa import chết:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:22-26`:
    ```python
    pa_eff = float(getattr(world.params, 'pa_efficiency', 0.2))
    if not np.isfinite(pa_eff) or pa_eff <= 0.0:
        raise ValueError(f'Invalid pa_efficiency={pa_eff}')
    pa_slope = float(getattr(world, 'pa_slope', 1.0 / pa_eff))
    a = np.maximum(0., ack_us * 1e-6 * (base_pa + pa_slope * (ack_power_w - base_rf)))
    ```
  - `scripts/gpu/train_one_hop_power_v365.py:24`: xóa `_frame_radio_energy_j_per_world` và `_sample`, chỉ giữ `from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362`.

- **`[X2-C04]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`, `PARTIAL_FIX_V386`) — Giữ bất biến lược đồ JSON trong `episode_summary()`:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:37-42`: luôn duyệt qua 5 khóa cố định `METRIC_KEYS` để `mean_target_coverage` luôn tồn tại (mang giá trị `None` khi mọi episode có `targets == 0`):
    ```python
    def episode_summary(state):
        n = state['episodes']
        totals, counts = state.get('totals', {}), state.get('counts', {})
        means = {}
        for key in METRIC_KEYS:
            denom = counts.get(key, n if key in totals and key != 'target_coverage' else 0)
            means['mean_' + key] = (float(totals[key]) / float(denom)) if (key in totals and denom) else None
        return dict(episodes=n, **means,
            termination_reasons=dict(state['termination_reasons']),
            recent_episodes=list(state['recent']),
            scope='training rollouts; no held-out evaluation', recent_episode_limit=32)
    ```

- **`[X2-C11]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`) — Cho phép `--replay-capacity` kèm `--config` & kiểm tra `start_step >= end_step` trước cấp phát RAM:**
  - `scripts/gpu/one_hop_cli_v383.py:129`: thêm `'replay_capacity'` vào tập `operational` (và gán `config['replay_capacity'] = a.replay_capacity` nếu truyền tường minh).
  - `scripts/gpu/train_one_hop_power_v365.py:153, 199-200`: tính `end_step` và gọi `peek_checkpoint_next_step(resume_path) >= end_step` **trước** khi cấp phát `JointTensorReplayV383(replay_capacity, actor_obs_dim)` (~2.31 GB).

- **`[X2-C14]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`) — Đồng bộ TTL 1-hop theo `route_expiry`:**
  - `scripts/gpu/one_hop_world_v365.py:50-59`: giữ `if last < 0 or s.now[e] < last: return False`, bỏ điều kiện `s.now[e] - last >= ROUTE_TTL_US` (lệch `328–350 µs` airtime HELLO), dùng duy nhất `if s.route_expiry[e, u, neighbor] <= s.now[e]: return False`.

- **`[X2-C18]` (`MEDIUM`, `SHARED_CORE`) — `MaskedAdamV383` không trạng thái, ownership check & tuần tự hóa `state_dict`:**
  - `uav_network/algorithms/core/masked_adam_v383.py`: ánh xạ theo `(group_idx, param_idx)` kèm `ValueError` nếu truyền parameter không thuộc optimizer; thêm `step(closure=None, *, masks=None)` dọn `self._pending_masks.clear()` trong `finally:`; lưu/phục hồi `"pending_masks"` trong `state_dict()` / `load_state_dict()`.

- **`[X2-C20]` (`LOW`, `SHARED_CORE`) — Sàn dương `MIN_GRAD_SCALE = 1.0` trong `precision.py`:**
  - `uav_network/algorithms/core/precision.py:151-159`: đặt `MIN_GRAD_SCALE = 1.0`, kẹp `state["scale"] = max(MIN_GRAD_SCALE, float(before) * float(state["backoff_factor"]))`; nếu `before <= MIN_GRAD_SCALE` liên tiếp `16` bước vẫn `norm_reduction_overflow`, ném `FloatingPointError` (giữ nguyên `count["applied"]` theo `X2-R02`).

- **`[X2-C21]` (`LOW`, `SHARED_CORE`) — Bật `UAV_HYBRID_PINNED_STAGING="1"` mặc định & thống nhất `replace: bool`:**
  - `uav_network/algorithms/core/hybrid_replay.py`: đổi mặc định `UAV_HYBRID_PINNED_STAGING` từ `"0"` sang `"1"` trên CUDA (tái sử dụng staging tensor theo `batch_size`), bổ sung `replace: bool = True` và kiểm tra biên `not replace and batch_size > self.size`.
  - `uav_network/algorithms/core/one_hop_replay_v383.py:43`: hỗ trợ `sample(self, batch_size, rng, *, replace: bool = True)` (`O(B)` qua `rng.integers` khi `replace=True`, `rng.choice(..., replace=False)` khi `replace=False` kèm kiểm tra `batch_size <= self._size`).

- **`[X2-C23]` (`LOW`, `SHARED_CORE`) — Cấm `masac.actor_batch_norm=True` trong `LearnerConfig.validate()`:**
  - `uav_network/algorithms/configuration/schema.py:127-142`: kiểm tra kiểu `bool` cho `actor_batch_norm` và thêm `if self.masac.actor_batch_norm: raise ValueError("MASAC actor_batch_norm is unsupported by HybridActor")`.

- **`[X2-C24]` (`LOW`, `SHARED_CORE`) — Cô lập `HybridReplayBuffer.state_dict(copy=True)` & lưu RNG trong `checkpoints.py`:**
  - `uav_network/algorithms/core/hybrid_replay.py:207`: đổi chữ ký mặc định thành `def state_dict(self, *, copy: bool = True)`.
  - `uav_network/algorithms/core/checkpoints.py`: gọi `capture_rng_state_v386` / `restore_rng_state_v386` từ `rng_state_v386.py` dưới khóa `"rng_v386"` (tương thích ngược checkpoint cũ thiếu khóa RNG).

- **`[X2-C26]` (`MEDIUM`, `LEGACY`) — Đồng bộ `train_joint_radio_v345.py`:**
  - Gỡ trần `steps <= 1000`, thay Python list 4096 bằng `JointTensorReplayV383`, đặt kênh RF UAV chết trong warmup về `-1.0` (`25 mW`), tính idle baseline qua `funded_idle_baseline_v386`, và chia `mean_p_*` theo `active_uav_steps`.

- **`[X2-C27]` (`LOW`, `LEGACY`) — Mở rộng `train_localobs_v376.py`:**
  - Gỡ giới hạn `steps <= 1000` (yêu cầu `steps >= 2`), kiểm tra `batch_size <= envs * steps`, bổ sung và chuyển tiếp `learning_starts_transitions`, `replay_capacity`, `checkpoint_path`, `checkpoint_interval`, `resume_path`, `stop_after_steps` xuống `run_one_hop_cpu_v365()`.

---

### Nhóm B — 3 `RESEARCH_DESIGN` (Cấu hình Ablation + Kiểm định Thực nghiệm Trước Khi Đổi Mặc Định)

> **Nguyên tắc bất biến:** Giữ nguyên giá trị mặc định của bài báo V386 để không làm lệch các đường cong đã nghiệm thu; mọi thay đổi giả định vật lý/khám phá/kiến trúc đều đi qua tham số cấu hình tường minh và được ghi vào `effective_config`.

1. **`[X2-C05]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`) — Chi phí biên TX vs. Idle Baseline & Ràng buộc Schema `idle_power_w`:**
   - **Cờ cấu hình (`one_hop_energy_ledger_v386.py` & `train_one_hop_power_v365.py`):**
     `idle_baseline_mode: Literal["rx_only_v386", "full_dt_marginal"] = "rx_only_v386"`:
     - `"rx_only_v386"` *(mặc định)*: `idle_exposure = idle_w * max(0, dt_s - tx_us * 1e-6)` (phạt toàn bộ `P_TX_DC * t_tx`).
     - `"full_dt_marginal"` *(ablation)*: `idle_exposure = idle_w * dt_s` (chỉ phạt chi phí biên `(P_TX_DC - idle_w) * t_tx`).
   - **Ràng buộc an toàn (`v380_neighbor82_schema.py:93`):**
     Thêm tham số `allow_super_idle: bool = False`. Mặc định từ chối ngay khi `idle_power_w > rx_power_w`, và khi bật `idle_baseline_mode == "full_dt_marginal"` mà `idle_power_w > pa_dc_w` (tránh chi phí biên âm phi vật lý).
   - **Kế hoạch thực nghiệm:** Chạy đối chứng 3 seed (`44, 45, 46`) giữa `"rx_only_v386"` và `"full_dt_marginal"`, đo tỷ lệ `SILENT (0)` vs `PEER/GCS`, `mean_p_data_w` và `target_coverage`.

2. **`[X2-C09]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`) — Phân phối lấy mẫu XY trên đĩa đơn vị khi Warmup:**
   - **Phần `CODE_BUG` sửa ngay (không cần cờ):** Khi `in_warmup=True`, bỏ qua hoàn toàn `model.act(obs, ...)` và bỏ dòng dead code nhân `0.` trước `_mask_inactive_cont`, chuyển vào `sample_warmup_actions_v386()`.
   - **Phần `RESEARCH_DESIGN` (Cờ ablation):** `warmup_xy_sampling: Literal["legacy_square_clip", "polar_uniform_disk"] = "legacy_square_clip"`:
     - `"legacy_square_clip"` *(mặc định)*: bảo toàn phân phối warmup V385/V386 (`21.46%` mẫu trên biên `||xy|| == 1`).
     - `"polar_uniform_disk"` *(ablation)*: $r = \sqrt{U[0,1]}, \theta \sim U[0, 2\pi)$ — phân bố diện tích đều `1/π` trên đĩa.
   - **Kế hoạch thực nghiệm:** So sánh tốc độ khám phá vùng biên và tốc độ hội tụ giai đoạn đầu (0–50k transitions) giữa 2 chế độ.

3. **`[X2-C13]` (`MEDIUM`, `ACTIVE_NEIGHBOR82`) — Shared Team Critic & Lịch suy giảm `epsilon` trong `HybridMATD3V344`:**
   - **Cờ cấu hình (`hybrid_matd3_v344.py` & `train_one_hop_power_v365.py`):**
     - `share_team_critic: bool = False` *(mặc định `False` giữ 6 cặp twin critic như V386; khi `True`, dùng chung 1 cặp twin critic cho scalar team reward -> giảm 6× VRAM & compute critic)*.
     - `epsilon_end: float | None = None`, `epsilon_decay_steps: int = 0` *(mặc định `None` giữ `epsilon=0.3` cố định; khi cấu hình, runner gọi `linear_epsilon_schedule()` sau warmup)*.
   - **Kế hoạch thực nghiệm:** Đánh giá `share_team_critic=True` + `epsilon: 0.3 -> 0.05` vs cấu hình baseline trên 5 seed để xác minh không mất chất lượng định tuyến đa chặng trước khi cân nhắc làm mặc định.

---

## 6. MA TRẬN NON-MOCKED REGRESSION TESTS (100% THỰC CHẤT, KHÔNG MOCK NÔNG)

| File Test (`tests/v386/`) | Mã lỗi phủ | Kịch bản thực tế (PyTorch / Warp CPU / World thật) | Assertion bất biến (Invariant) |
|---|---|---|---|
| `test_x2_wave0_ledger_metrics.py` | `X2-C01`, `X2-C02`, `X2-C03`, `X2-C04` | (1) 6 UAV có `prop_i = -1.5e-3 J` & `tx_nom = 0, tx_funded = 5e-5 J` qua `decompose_step_energy_v386`; (2) `pa_efficiency = 0.25`; (3) Legacy `episode_state` thiếu `'counts'` với `episodes=10` & toàn bộ `targets=0`. | `prop_sum < -1e-3` ném `RuntimeError`; `hello_j + data_j + ack_j + listen_j == funded_radio_j`; `ack_j == 4.8 J`; không `KeyError`, `mean_return == 5.0`, `'mean_target_coverage' in summary and summary['mean_target_coverage'] is None`. |
| `test_x2_wave0_neighbor82_runner.py` | `X2-C06`, `X2-C07`, `X2-C08`, `X2-C10`, `X2-C12` | (1) Chạy `run_one_hop_cpu_v365` dừng đúng bước terminal `done=True`; (2) UAV chết giữa bước với `dt_s=0.25`; (3) `max_learned_power_w=0.05`; (4) Save/restore RNG & weight `Inf`; (5) Batch toàn UAV chết qua `HybridMATD3V344.update()`. | `gcs_metrics['rows'][0]['time_us'] > 0`; `mean_p_hello_w == 0.1`, `active_uav_seconds == active_count * 0.25`; `prior_hello` tại `0.05 W` khớp `executed[..., 2:4]` (`-0.8947`); `restore_rng_state_v386` bit-exact không chứa `uint32` tensor; `actor_loss is None` và `target_actors` bất biến. |
| `test_x2_wave1_shared_core.py` | `X2-C15`, `X2-C16`, `X2-C17`, `X2-C19`, `X2-C22` | (1) `MASAC` với nửa batch chết + `log_alpha=15.0`; (2) `MATD3` bật `actor_batch_norm=True, share_actor_parameters=True`; (3) `canonical_continuous` cho UAV `SILENT`; (4) `precision.last_applied['critic']=False` với grad `inf`; (5) FP16 logit `[[0.0, -20.0]]`. | `probs_dead == SILENT`, `log_probs == 0`, `log_alpha <= 5.0`; `num_batches_tracked` tăng đúng `+1`/step và target BN bằng `running_mean` online; `cont_rf == -1.0`; `updates` không tăng & `critic_gradient_clipped == 0.0`; nhánh `idx=1` giữ gradient hữu hạn khác 0. |
| `test_x2_wave1_legacy_baselines.py` | `X2-C25` | Chạy `VanillaMATD3`, `VanillaMASAC`, `GPUHybridReplayBuffer` với UAV chết, `multi_opt == 0`, và hành động vượt đĩa `||xy|| > 1`. | `GPUHybridReplayBuffer.obs.dtype == torch.float32`; `log_alpha_d` đứng yên khi `multi_opt == 0`; `xy` chiếu lên đĩa `||xy|| <= 1.0`. *(Kiểm chứng `canonical_continuous.py` nguyên vẹn theo `X2-R03`.)* |
| `test_x2_wave2_ops_replay_legacy.py` | `X2-C11`, `X2-C14`, `X2-C18`, `X2-C20`, `X2-C21`, `X2-C23`, `X2-C24`, `X2-C26`, `X2-C27` | (1) CLI `--config --replay-capacity 2048` & resume đã xong; (2) TTL tại `now = t0 + ROUTE_TTL_US + 150`; (3) `MaskedAdamV383` truyền param ngoại lai & `state_dict`; (4) `Precision` overflow 2000 lần; (5) `JointTensorReplayV383` `replace=True/False` & `state_dict(copy=True)`; (6) `schema.validate()` với `masac.actor_batch_norm=True`; (7) `train_localobs_v376` với `steps=2500`. | Resume ném `ValueError` trước khi alloc 2.31 GB; mask TTL dùng `route_expiry` khớp Warp; `MaskedAdamV383` ném `ValueError` và xóa sạch `_pending_masks`; `scale >= 1.0`; `state_dict()` cô lập khỏi ghi đè; `schema` ném `ValueError`. |
| `test_x2_wave2_research_ablation.py` | `X2-C05`, `X2-C09`, `X2-C13` | (1) So sánh `idle_baseline_mode="rx_only_v386"` vs `"full_dt_marginal"` & guard `idle_power_w > pa_dc_w`; (2) So sánh `warmup_xy_sampling="legacy_square_clip"` vs `"polar_uniform_disk"` trên 40,000 mẫu; (3) `HybridMATD3V344(..., share_team_critic=True)` & `linear_epsilon_schedule`. | Chênh lệch `exempt` đúng bằng `idle_w * tx_s`; `polar_uniform_disk` có `< 1%` mẫu ở `r > 0.999` (so với `21.46%`) và `P(r <= 0.5) ≈ 0.25`; `len(critic1) == 1` hoặc tham số giảm `6×`, `eps` giảm tuyến tính đúng biên. |

---

## 7. CỔNG KIỂM ĐỊNH CUỐI CÙNG (`<= 500 LOC/FILE` & `PYTEST`)

```bash
# 1) Kiểm tra trần <= 500 LOC cho 100% file sửa đổi và file mới:
wc -l \
  scripts/gpu/train_one_hop_power_v365.py \
  scripts/gpu/one_hop_step_utils_v386.py \
  scripts/gpu/one_hop_energy_ledger_v386.py \
  scripts/gpu/one_hop_episode_metrics_v383.py \
  scripts/gpu/one_hop_checkpoint_v383.py \
  scripts/gpu/one_hop_cli_v383.py \
  scripts/gpu/one_hop_world_v365.py \
  scripts/gpu/v380_neighbor82_schema.py \
  scripts/gpu/train_joint_radio_v345.py \
  scripts/gpu/train_localobs_v376.py \
  uav_network/algorithms/core/rng_state_v386.py \
  uav_network/algorithms/core/learner_update_utils_v386.py \
  uav_network/algorithms/masac/learner.py \
  uav_network/algorithms/matd3/learner.py \
  uav_network/algorithms/baselines/hybrid_matd3_v344.py \
  uav_network/algorithms/baselines/vanilla.py \
  uav_network/algorithms/baselines/vanilla_masac.py \
  uav_network/algorithms/core/models.py \
  uav_network/algorithms/core/action_utils.py \
  uav_network/algorithms/core/precision.py \
  uav_network/algorithms/core/masked_adam_v383.py \
  uav_network/algorithms/core/hybrid_replay.py \
  uav_network/algorithms/core/one_hop_replay_v383.py \
  uav_network/algorithms/core/checkpoints.py \
  uav_network/algorithms/configuration/schema.py

# 2) Chạy toàn bộ ma trận Non-Mocked Regression Tests:
pytest -q tests/v386/test_x2_wave0_ledger_metrics.py \
          tests/v386/test_x2_wave0_neighbor82_runner.py \
          tests/v386/test_x2_wave1_shared_core.py \
          tests/v386/test_x2_wave1_legacy_baselines.py \
          tests/v386/test_x2_wave2_ops_replay_legacy.py \
          tests/v386/test_x2_wave2_research_ablation.py
```
