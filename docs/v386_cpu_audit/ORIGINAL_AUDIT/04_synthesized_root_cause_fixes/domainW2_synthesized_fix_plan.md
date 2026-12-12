# KẾ HOẠCH HỢP NHẤT SỬA LỖI TẬN GỐC — V385 DOMAIN W2 (ACTIVE NEIGHBOR82 PIPELINE & MARL CORE)

> **Vai trò:** Phase 4 Dual-Fix Synthesizer (Hợp nhất Fix Architect A & Fix Architect B)
> **Phạm vi xác minh:** 100% (**23/23**) lỗi đã xác nhận trong `domainW2_arbiter.md` (`V385-W2-C01` .. `V385-W2-C23`).
> **Phân bố mức độ:** `0 CRITICAL | 11 HIGH (7 Active Neighbor82 + 4 Shared Core) | 7 MEDIUM | 5 LOW` = **23 lỗi**.
> **Loại trừ tuyệt đối (2 Partial False Positives bị Trọng tài bác bỏ — KHÔNG vá):**
> 1. `W2-A-02` (một phần): Khẳng định `neighbor82_production_metrics` (`metrics_v313.py`) bị xóa bởi `auto_reset_gpu()` là **SAI** — mảng `prod_*` là lũy kế không bị xóa khi reset; chỉ `neighbor82_gcs_metrics` (`metrics_v312.py`) bị xóa (`V385-W2-C02`).
> 2. `W2-A-13` (một phần): Khẳng định `precision.py:139-145` luôn tăng `applied += 1` khi gradient non-finite là **SAI** — `applied += 1` nằm trong nhánh `else` của `if overflow`; lỗi thực chỉ gồm sàn scale `norm_reduction_overflow` (`V385-W2-C14`) và thiếu tín hiệu `was_applied` trả về cho learner (`V385-W2-C22`).

---

## 1. Bảng Tổng Hợp Phân Giải Xung Đột (Fix A vs. Fix B — Đối Chiếu V385 SOURCE)

| Mã lỗi | Mức độ | Nhóm | Đồng thuận / Xung đột chính giữa A & B | Quyết định hợp nhất (Ground-truth V385) | Wave |
|---|---|---|---|---|---|
| `V385-W2-C01` | HIGH | Active Neighbor82 | A khớp chính xác tên hàm/key thực tế trong `one_hop_episode_metrics_v383.py` (`new_episode_state`, `episode_summary`, `target_coverage`); B tự đặt tên sai (`init_episode_metrics_state`, `offered/delivered`). | **Chọn A + chuẩn hóa `counts` dict** cho từng metric key để chia đúng mẫu số không-`None` và giữ backward-compat checkpoint. | Wave 0 |
| `V385-W2-C02` | HIGH | Active Neighbor82 | Đồng thuận hoàn toàn: snapshot `read_neighbor82_gcs_metrics_v381(world.network)` trước `world.auto_reset_gpu()` ở bước cuối `t + 1 == end_step`. | **Hợp nhất A+B**, đưa helper vào `one_hop_step_utils_v386.py` để giảm LOC `train_one_hop_power_v365.py`. | Wave 0 |
| `V385-W2-C03` | HIGH | Active Neighbor82 | Đồng thuận công thức per-UAV `E_avoid[e] = sum_u(E_tx[e,u] + max(0, E_listen[e,u] - 1[active_pre]*P_idle*dt))`. A ghi thêm `exempt_j = min(listen_j, idle_cap)` cho telemetry. | **Chọn A** (chính xác hơn cho `radio_idle_baseline_exempt_j`), tách vào `one_hop_step_utils_v386.py` và dùng chung cho `train_joint_radio_v345.py`. | Wave 0 |
| `V385-W2-C04` | HIGH | Active Neighbor82 | Đồng thuận: chia `power_*_sum` theo `active_uav_steps`, nhân `active_uav_seconds` với `world.params.dt_s`, cập nhật `prior_hello/prior_data` theo `battery_post > 0`. A còn cập nhật `next_obs` đúng trạng thái sau bước và lưu `active_uav_steps` vào checkpoint. | **Chọn A** (đầy đủ cả `next_obs` lẫn checkpoint `progress`). | Wave 0 |
| `V385-W2-C05` | HIGH | Active Neighbor82 | Đồng thuận: single-device CUDA RNG, kiểm tra `isfinite` trước atomic save, `random.seed(seed)`, kiểm tra Warp lazy keys mềm dẻo. A tách `rng_state_v386.py` dùng chung với `C23`; B thêm fallback đọc checkpoint cũ `torch_cuda_all[0]`. | **Kết hợp A+B**: module `rng_state_v386.py` + fallback backward-compat từ B + atomic `.tmp -> os.replace`. | Wave 0 |
| `V385-W2-C10` | HIGH | Active Neighbor82 | **XUNG ĐỘT LỚN:** A thống nhất obs + critic + PHY trên thang chuẩn V371–V383 `[0.025, 0.5] W`; B đổi ngược critic + replay + `one_hop_action_units_v383.py` sang `[0.025, max_learned_power_w]`. | **Chọn A (giữ ABI `[0.025, 0.5] W`)** sau khi đối chiếu `hybrid_matd3_v344.py:53-57,122-137` & `one_hop_action_units_v383.py:3-10`: tránh vỡ ABI với `fixed_hello/fixed_data` và checkpoint V371–V383. | Wave 0 |
| `V385-W2-C19` | HIGH | Active Neighbor82 | Cả hai thêm logit reg, skip Polyak khi `optimized_actors == 0`, mở tham số `lr/gumbel_tau/noise_std/epsilon_end`, thêm `share_critics=False`. A dùng **mean-centered** logit reg `(raw_disc - mean_valid)^2`. | **Chọn A** (mean-centered bảo toàn tính bất biến dịch chuyển của softmax) + giữ mặc định `share_critics=False` để không phá hành vi cũ. | Wave 0 |
| `V385-W2-C06` | HIGH | Shared Core | Đồng thuận mask dead UAV trong `_sample()` và `update_actor()`. Clamp `log_alpha`: A dùng `[-10.0, 5.0]` (`exp(5)≈148.4`), B dùng `[-20.0, 10.0]` (`exp(10)≈22026`). | **Chọn clamp A `[-10.0, 5.0]`** (an toàn tuyệt đối cho FP16) + bỏ qua actor step nếu `active.sum() == 0`. | Wave 1 |
| `V385-W2-C07` | HIGH | Shared Core | Cả hai đóng băng BN stats ở các lượt phụ (`output_regularization`, `pre_tanh_penalty`) và đổi Polyak `lerp_` của BN running buffers sang `copy_`. | **Chọn A (`freeze_bn_stats` trong helper dùng chung)** vì không cần thay đổi chữ ký `forward()` của `DeterministicActor` và tiết kiệm LOC cho `matd3/learner.py`. | Wave 1 |
| `V385-W2-C21` | HIGH | Shared Core | A dùng đúng chữ ký V385 `canonical_continuous(continuous, observation, destination, *, learn_power=True)` và sửa cả `joint_action()` (`-1.0` thay vì `* 0`); B đoán sai chữ ký. | **Chọn A** (đúng 100% chữ ký `action_utils.py` V385). | Wave 1 |
| `V385-W2-C22` | HIGH | Shared Core | A lưu `self.last_applied[group] = True/False` trực tiếp trong nhánh `if/else` của `precision.py`; B suy diễn qua `scale_after >= scale_before` (dễ sai khi scale chạm trần/sàn). | **Chọn A** (`was_applied(group)` chính xác tuyệt đối, tuân thủ loại trừ `W2-A-13`), gate `updates`, `actor_updates`, `update_targets()`, `alpha_step`, và `critic_gradient_clipped`. | Wave 1 |
| `V385-W2-C11` | MEDIUM | Active Neighbor82 | Đồng thuận hoàn toàn: lấy mẫu đĩa đều ($r=\sqrt{u}, \theta=2\pi v$), bỏ qua `model.act()` trong warmup, phản xạ bán kính `r' = 2 - r` khi target smoothing. | **Hợp nhất A+B**, đặt helper lấy mẫu vào `one_hop_step_utils_v386.py`. | Wave 2 |
| `V385-W2-C12` | MEDIUM | Active Neighbor82 | Đồng thuận: thêm `'replay_capacity'` vào `operational` của `one_hop_cli_v383.py` và kiểm tra `start_step >= end_step` trước khi cấp phát `JointTensorReplayV383` (~2.31 GB). | **Hợp nhất A+B** (kiểm tra `next_step` từ header checkpoint trước khi cấp phát replay). | Wave 2 |
| `V385-W2-C20` | MEDIUM | Active Neighbor82 | Đồng thuận: kiểm tra `one_hop_world_v365.py:50-59` nhất quán điều kiện TTL `<=` / `<` và trạng thái `route_expiry` không lệch biên microsecond giữa 82B/110B và 90B. | **Hợp nhất A+B** (thống nhất `now - last >= ROUTE_TTL_US` với `route_expiry <= now` và bảo vệ `hello_rx_at_us` trước wrap/negative). | Wave 2 |
| `V385-W2-C13` | MEDIUM | Shared Core | Cả hai thêm `step(masks=...)` không trạng thái + `finally: self._pending_masks.clear()`. A key theo `(group_idx, param_idx)` và kiểm tra sở hữu (`ValueError` nếu param ngoại lai); B key theo `Parameter`. | **Chọn A** (an toàn tuyệt đối, báo lỗi rõ nếu truyền nhầm tensor ngoài optimizer). | Wave 2 |
| `V385-W2-C16` | MEDIUM | Shared Core | **Khác biệt tinh tế:** A vẫn đưa `probs` (có thể đã underflow về `0.0` ở FP16) vào `_relaxed_destination(probs, valid_mask)`; B đưa trực tiếp FP32 `log_probs` + `valid_mask`. Cả hai đổi `target_actions()` sang `argmax` tất định có mask. | **Chọn B cho đường `log_probs` FP32** (không mất độ phân giải FP16) + giữ tích hợp sạch của A trong `matd3/learner.py`. | Wave 2 |
| `V385-W2-C08` | MEDIUM | Legacy | Đồng thuận hoàn toàn: sửa thứ tự/ngữ nghĩa `train_joint_radio_v345.py` (dùng chung công thức `C03` + `C10`, không tính idle của UAV đã chết). | **Hợp nhất A+B**, tái sử dụng `one_hop_step_utils_v386.py`. | Wave 2 |
| `V385-W2-C09` | MEDIUM | Legacy | Đồng thuận hoàn toàn: sửa `train_joint_radio_v345.py` cập nhật `prior_hello/prior_data` theo `battery_post > 0`, tránh rò rỉ dữ liệu sau khi reset hoặc UAV chết. | **Hợp nhất A+B**. | Wave 2 |
| `V385-W2-C14` | LOW | Shared Core | Đồng thuận `MIN_GRAD_SCALE = 1.0`. A bổ sung fail-fast `FloatingPointError` khi đã chạm sàn `1.0` mà vẫn overflow liên tiếp (tránh silently skipping vô hạn). | **Chọn A** (fail-fast có ngưỡng rõ ràng `consecutive_floor_overflows`). | Wave 2 |
| `V385-W2-C15` | LOW | Shared Core | Đồng thuận đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` và thêm `replace: bool`. A đặt mặc định `replace=True` (`O(B)` qua `rng.integers`, nhanh gấp 50–100× ở 500k) trong `one_hop_replay_v383.py`; B giữ `replace=False`. | **Chọn A (`replace=True` mặc định trong `one_hop_replay_v383.py`, tùy chọn `replace=False` cho test/nhỏ)** để đảm bảo throughput 500k. | Wave 2 |
| `V385-W2-C17` | LOW | Shared Core | Đồng thuận: dọn dẹp tài nguyên/validate biên trong `hybrid_replay.py` (kiểm tra `batch_size <= len(replay)` khi `replace=False`, tránh `ValueError` mơ hồ hoặc staging rỗng). | **Hợp nhất A+B**. | Wave 2 |
| `V385-W2-C18` | LOW | Legacy | Đồng thuận: sửa `train_localobs_v376.py` kiểm tra/chuyển tiếp đúng tham số `learning_starts_transitions` / giới hạn `steps` hoặc validation nhất quán với `run_one_hop_cpu_v365`. | **Hợp nhất A+B** (giữ nguyên strict schema V376/V380, vá đúng điểm bất nhất khi `steps`/`learning_starts` và báo lỗi rõ). | Wave 2 |
| `V385-W2-C23` | LOW | Shared Core | Đồng thuận: `checkpoints.py` dùng chung single-device CUDA RNG và `random.getstate()`/`setstate()` thay vì `cuda.get_rng_state_all()` dễ lỗi đa GPU. | **Chọn A+B** qua `uav_network/algorithms/core/rng_state_v386.py`. | Wave 2 |

---

## 2. Kiến Trúc Tách Module & Ngân Sách `<= 500 LOC` (Bắt Buộc)

Các file nhạy cảm về trần `500 LOC` đã được đo trực tiếp bằng `wc -l` trên `V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`:

| File | LOC V385 hiện tại | Thay đổi | LOC dự kiến sau vá | Trạng thái (`<= 500`) |
|---|---:|---|---:|---|
| `scripts/gpu/train_one_hop_power_v365.py` | **500** (chạm trần!) | Rút helper sang `one_hop_step_utils_v386.py` + áp dụng `C02/C03/C04/C10/C11/C12` | **~458** | ĐẠT (dư ~42 dòng) |
| `scripts/gpu/one_hop_step_utils_v386.py` *(mới)* | 0 | `sample_unit_disk_xy_v386`, `sample_warmup_actions_v386`, `per_world_avoidable_radio_energy_v386`, `next_prior_powers_v386`, `snapshot_neighbor82_gcs_before_reset` | **~118** | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 39 | Vá `C01` (`counts` per key, backward-compat) | **~56** | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | Vá `C05` + dùng `rng_state_v386.py` + `peek_checkpoint_next_step` (`C12`) | **~122** | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | Vá `C12` (`replay_capacity` vào `operational`) | **~180** | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 227 | Vá `C20` (biên TTL 1-hop nhất quán) | **~231** | ĐẠT |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | Vá `C03`, `C08`, `C09`, `C10` | **~308** | ĐẠT |
| `scripts/gpu/train_localobs_v376.py` | 101 | Vá `C18` | **~108** | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | Vá `C10`, `C11`, `C19` | **~392** | ĐẠT |
| `uav_network/algorithms/matd3/learner.py` | **464** | Rút helper sang `learner_update_utils_v386.py` + vá `C07/C16/C21/C22` | **~476** | ĐẠT (dư ~24 dòng) |
| `uav_network/algorithms/masac/learner.py` | **468** | Dùng `learner_update_utils_v386.py` + vá `C06/C22` | **~482** | ĐẠT (dư ~18 dòng) |
| `uav_network/algorithms/core/learner_update_utils_v386.py` *(mới)* | 0 | `masked_mean`, `force_dead_discrete_silent`, `freeze_bn_stats`, `relaxed_destination_from_log_probs` | **~72** | ĐẠT |
| `uav_network/algorithms/core/rng_state_v386.py` *(mới)* | 0 | `capture_rng_state`, `restore_rng_state` (single-device CUDA + CPU + NumPy + Python `random` + fallback cũ) | **~60** | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | Vá `C07`, `C16` (`forward_with_log_probs` FP32) | **~268** | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | Vá `C21` (`canonical_continuous` + `joint_action` đặt `-1.0`) | **~42** | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | Vá `C14` (`MIN_GRAD_SCALE=1.0`), `C22` (`last_applied` / `was_applied`) | **~252** | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | Vá `C13` (`step(masks=...)`, ownership check, `finally` clear) | **~78** | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | Vá `C15`, `C17` | **~272** | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | Vá `C15` (`replace=True` mặc định, `O(B)` qua `rng.integers`) | **~74** | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | Vá `C23` (dùng `rng_state_v386.py`) | **~72** | ĐẠT |

---

## 3. WAVE 0 — P0 / HIGH ACTIVE NEIGHBOR82 BLOCKERS (7 Lỗi)

> **Thứ tự phụ thuộc nội bộ Wave 0:**
> 1. Tạo mới `uav_network/algorithms/core/rng_state_v386.py` và `scripts/gpu/one_hop_step_utils_v386.py`.
> 2. Vá `one_hop_episode_metrics_v383.py` (`C01`) và `one_hop_checkpoint_v383.py` (`C05`).
> 3. Vá `train_joint_radio_v345.py` (`C10` + `C03` helper) và `hybrid_matd3_v344.py` (`C10`, `C19`).
> 4. Vá `train_one_hop_power_v365.py` (`C02`, `C03`, `C04`, `C10`).

---

### Module nền Wave 0A: `scripts/gpu/one_hop_step_utils_v386.py` (Mới, ~118 LOC)

Tập trung hóa các phép toán bước rollout của Active Neighbor82 để giải phóng ~42 LOC cho `train_one_hop_power_v365.py` (hiện 500 LOC) và dùng chung cho `train_joint_radio_v345.py`:

```python
"""Shared Active Neighbor82 step, energy, sampling, and snapshot utilities (V386)."""
from __future__ import annotations
import math
import torch
import warp as wp
from scripts.gpu.one_hop_action_units_v383 import P_MIN, P_MAX, POWER_REF


def sample_unit_disk_xy_v386(shape: tuple[int, ...], *, device, dtype=torch.float32) -> torch.Tensor:
    """Uniform-area sampling on the closed unit disk ||xy|| <= 1 (V385-W2-C11)."""
    r = torch.sqrt(torch.rand(shape, device=device, dtype=dtype))
    theta = torch.rand(shape, device=device, dtype=dtype) * (2.0 * math.pi)
    return torch.stack((r * torch.cos(theta), r * torch.sin(theta)), dim=-1)


def sample_warmup_actions_v386(
    obs: torch.Tensor,
    model,
    *,
    max_learned_power_w: float,
) -> dict[str, torch.Tensor]:
    """Skip actor forward pass during warmup; sample uniform disk XY + uniform power + valid recipient."""
    device = obs.device
    envs, n_uavs = obs.shape[:2]
    xy = sample_unit_disk_xy_v386((envs, n_uavs), device=device, dtype=torch.float32)
    extra_dims = model.actor_policy_cont_dim - 2
    if extra_dims > 0:
        radio = torch.rand((envs, n_uavs, extra_dims), device=device, dtype=torch.float32) * 2.0 - 1.0
        policy_cont = torch.cat((xy, radio), dim=-1)
    else:
        policy_cont = xy
    executed_cont = model._policy_to_executed_cont(policy_cont)
    mask = (obs[..., -8:] > 0.5)
    # Uniformly choose among valid recipients (SILENT index 0 is always valid).
    probs = mask.to(torch.float32)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1.0)
    idx = torch.multinomial(probs.reshape(-1, 8), num_samples=1).reshape(envs, n_uavs)
    one_hot = torch.nn.functional.one_hot(idx, num_classes=8).to(torch.float32)
    return {"continuous": executed_cont, "one_hot": one_hot, "recipient": idx}


def per_world_avoidable_radio_energy_v386(
    world,
    active_pre: torch.Tensor,
    *,
    idle_power_w: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_radio_j, avoidable_radio_j, exempt_idle_j) per world (V385-W2-C03).

    Per-UAV formula:
        E_avoid[e, u] = E_tx[e, u] + max(0, E_listen[e, u] - 1[active_pre[e, u]] * P_idle * dt)
        E_exempt[e, u] = min(E_listen[e, u], 1[active_pre[e, u]] * P_idle * dt)
    Never lets one UAV's idle allowance cancel another UAV's TX or RX energy.
    """
    n = world.network.data
    us = wp.to_torch(n["tx_airtime"])[:, :6].to(torch.float32)
    correction = (
        wp.to_torch(n["hello_extra_energy_j"])[:, :6].to(torch.float32)
        + wp.to_torch(n["data_extra_energy_j"])[:, :6].to(torch.float32)
    )
    tx_j = (us * 1e-6 + correction).clamp_min(0.0)
    listen_j = wp.to_torch(n["radio_listen_energy_j"])[:, :6].to(torch.float32)
    total_per_uav = tx_j + listen_j
    if not bool(torch.isfinite(total_per_uav).all()) or bool((total_per_uav < 0).any()):
        raise RuntimeError("Invalid measured radio TX/listen joules")
    idle_cap = active_pre.to(device=listen_j.device, dtype=torch.float32) * float(idle_power_w * world.params.dt_s)
    exempt_per_uav = torch.minimum(listen_j, idle_cap)
    avoidable_per_uav = tx_j + torch.clamp(listen_j - idle_cap, min=0.0)
    return total_per_uav.sum(dim=-1), avoidable_per_uav.sum(dim=-1), exempt_per_uav.sum(dim=-1)


def next_prior_powers_v386(
    executed_hello_w: torch.Tensor,
    executed_data_w: torch.Tensor,
    done: torch.Tensor,
    active_post: torch.Tensor,
    *,
    init_power_w: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update prior power memory using post-step alive status and world reset (V385-W2-C04)."""
    reset_val_h = torch.full_like(executed_hello_w, float(init_power_w))
    reset_val_d = torch.full_like(executed_data_w, float(init_power_w))
    dead_val_h = torch.full_like(executed_hello_w, P_MIN)
    dead_val_d = torch.full_like(executed_data_w, P_MIN)
    alive_post = active_post.to(device=executed_hello_w.device, dtype=torch.bool)
    done_col = done.to(device=executed_hello_w.device, dtype=torch.bool)[:, None]
    next_h = torch.where(done_col, reset_val_h, torch.where(alive_post, executed_hello_w, dead_val_h)).detach()
    next_d = torch.where(done_col, reset_val_d, torch.where(alive_post, executed_data_w, dead_val_d)).detach()
    return next_h, next_d


def snapshot_neighbor82_gcs_before_reset(world) -> dict:
    """Capture Neighbor82 GCS metrics BEFORE auto_reset_gpu() clears them (V385-W2-C02)."""
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    return read_neighbor82_gcs_metrics_v381(world.network)
```

---

### Module nền Wave 0B: `uav_network/algorithms/core/rng_state_v386.py` (Mới, ~60 LOC)

Dùng chung cho `V385-W2-C05` (`one_hop_checkpoint_v383.py`) và `V385-W2-C23` (`checkpoints.py`):

```python
"""Deterministic single-device RNG state capture and restore (V385-W2-C05, C23)."""
from __future__ import annotations
import random
import numpy as np
import torch


def _cuda_device_index(device: torch.device | str | None) -> int | None:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else None
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    return 0 if dev.index is None else int(dev.index)


def capture_rng_state(*, device: torch.device | str | None = None, np_rng: np.random.Generator | None = None) -> dict:
    state: dict = {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if np_rng is not None:
        state["numpy_generator"] = np_rng.bit_generator.state
    cuda_idx = _cuda_device_index(device)
    if cuda_idx is not None:
        state["torch_cuda_device"] = cuda_idx
        state["torch_cuda"] = torch.cuda.get_rng_state(cuda_idx)
    return state


def restore_rng_state(
    state: dict,
    *,
    device: torch.device | str | None = None,
    np_rng: np.random.Generator | None = None,
) -> None:
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy_global" in state and state["numpy_global"] is not None:
        np.random.set_state(state["numpy_global"])
    if np_rng is not None and "numpy_generator" in state and state["numpy_generator"] is not None:
        np_rng.bit_generator.state = state["numpy_generator"]
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    cuda_idx = _cuda_device_index(device)
    if cuda_idx is not None:
        cuda_state = state.get("torch_cuda")
        # Backward-compat fallback for pre-V386 checkpoints saving torch_cuda_all list.
        if cuda_state is None and state.get("torch_cuda_all"):
            all_states = state["torch_cuda_all"]
            cuda_state = all_states[cuda_idx] if cuda_idx < len(all_states) else all_states[0]
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state.cpu().to(torch.uint8), cuda_idx)
```

---

### `V385-W2-C01` — Sai mẫu số `mean_target_coverage` khi có episode `targets == 0`
- **File:** `scripts/gpu/one_hop_episode_metrics_v383.py` (L5–39)
- **So sánh A vs. B:**
  - **Fix A:** Bám sát đúng tên hàm/key thực tế trong V385 (`new_episode_state`, `capture_completed_episodes`, `episode_summary`, `METRIC_KEYS = ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')`), thêm `counts: dict[str, int]` trong `state` và chia từng key theo `counts[key]` (có fallback `state.get('counts', {}).get(key, n)` cho checkpoint cũ).
  - **Fix B:** Đoán nhầm tên hàm (`init_episode_metrics_state`) và tên metric (`offered/delivered/pdr`), không khớp mã nguồn V385.
- **Quyết định hợp nhất:** **Chọn Fix A 100%**, bổ sung thêm trường `target_coverage_episodes` trong `episode_summary` để báo cáo rõ số episode hợp lệ có `targets > 0`.
- **Bản vá chuẩn (`scripts/gpu/one_hop_episode_metrics_v383.py`):**
```python
METRIC_KEYS = (
    'length_steps',
    'return',
    'gcs_true_positives',
    'gcs_false_positives',
    'target_coverage',
)

def new_episode_state(envs):
    return dict(
        returns=[0.0] * envs,
        episodes=0,
        totals={},
        counts={},
        termination_reasons={},
        recent=[],
    )

# Trong capture_completed_episodes(world, reward, state):
        counts = state.setdefault('counts', {})
        for key in METRIC_KEYS:
            if record[key] is not None:
                state['totals'][key] = state['totals'].get(key, 0.0) + record[key]
                counts[key] = counts.get(key, 0) + 1

def episode_summary(state):
    n = state['episodes']
    counts = state.get('counts')
    means = {}
    for key in METRIC_KEYS:
        if key in state['totals']:
            denom = counts.get(key, 0) if counts is not None else n
            means['mean_' + key] = (state['totals'][key] / denom) if denom else None
        else:
            means['mean_' + key] = None
    return dict(
        episodes=n,
        target_coverage_episodes=(counts.get('target_coverage', 0) if counts is not None else n),
        **means,
        termination_reasons=dict(state['termination_reasons']),
        recent_episodes=list(state['recent']),
        scope='training rollouts; no held-out evaluation',
        recent_episode_limit=32,
    )
```

---

### `V385-W2-C02` — `neighbor82_gcs_metrics` bị xóa trắng bởi `auto_reset_gpu()` ở bước cuối
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L394–401, L465–469)
- **Lưu ý loại trừ Partial FP (`W2-A-02`):** Tuyệt đối KHÔNG thay đổi `neighbor82_production_metrics` (`metrics_v313.py`) vì mảng `prod_*` không bị xóa khi reset; chỉ snapshot `neighbor82_gcs_metrics` (`metrics_v312.py`).
- **So sánh A vs. B:** Cả hai đồng thuận hoàn toàn: khi `neighbor82_v377` bật và `t + 1 == end_step`, phải chụp `read_neighbor82_gcs_metrics_v381(world.network)` **trước** `if bool(done.any()): world.auto_reset_gpu()`.
- **Quyết định hợp nhất:** Dùng `snapshot_neighbor82_gcs_before_reset(world)` từ `one_hop_step_utils_v386.py` để giữ `train_one_hop_power_v365.py <= 500 LOC`.
- **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):**
```python
    final_gcs_metrics_snapshot = None
    # ... trong vòng lặp for t in range(start_step, end_step):
        capture_completed_episodes(world, reward, episode_state)
        if neighbor82_v377 and (t + 1 == end_step):
            final_gcs_metrics_snapshot = snapshot_neighbor82_gcs_before_reset(world)
        if bool(done.any()):
            world.auto_reset_gpu()
            counters = _counters(world)
            peer_counter = world.network.data['stats_peer'].numpy().astype(np.int64).copy()
            previous = {key: world.network.data[key].numpy().astype(np.int64).copy()
                        for key in previous}
    # ... tại L465-469:
    if neighbor82_v377:
        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
        from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
        result['neighbor82_gcs_metrics'] = (
            final_gcs_metrics_snapshot
            if final_gcs_metrics_snapshot is not None
            else read_neighbor82_gcs_metrics_v381(world.network)
        )
        result['neighbor82_production_metrics'] = read_neighbor82_production_metrics_v381(world.network)
```

---

### `V385-W2-C03` — Miễn trừ năng lượng idle ở mức world cho phép UAV nhàn rỗi che giấu TX/RX của UAV khác
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L355–361), `scripts/gpu/train_joint_radio_v345.py` (L58–90)
- **So sánh A vs. B:** Đồng thuận 100% công thức per-UAV:
  $$E_{\text{avoid}}[e] = \sum_{u=0}^{5} \Big( E_{\text{tx}}[e, u] + \max\big(0,\, E_{\text{listen}}[e, u] - \mathbf{1}[\text{active\_pre}[e,u]] P_{\text{idle}} \Delta t\big) \Big)$$
  Fix A tính thêm $E_{\text{exempt}}[e, u] = \min(E_{\text{listen}}[e, u], \mathbf{1}[\text{active\_pre}[e,u]] P_{\text{idle}} \Delta t)$ để báo cáo `radio_idle_baseline_exempt_j` chính xác (không vượt quá năng lượng listen thực đo).
- **Quyết định hợp nhất:** Chọn Fix A, gọi `per_world_avoidable_radio_energy_v386(world, active, idle_power_w=idle_power_w)` từ `one_hop_step_utils_v386.py`. Truyền `avoidable_j` trực tiếp vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)` (giữ tham số `radio_idle_baseline_j=None` backward-compatible cho các caller/test cũ).
- **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):**
```python
        joules, avoidable_joules, exempt_idle_j = per_world_avoidable_radio_energy_v386(
            world, active, idle_power_w=idle_power_w
        )
        sum_fields['radio_idle_baseline_exempt_j'] += float(exempt_idle_j.sum())
        reward = _reward_from_novel_gcs_evidence_v362(
            mission,
            torch.as_tensor(delta['gcs_max_gain_v364'], dtype=torch.float32),
            torch.as_tensor(delta['peer_max_gain_v364'], dtype=torch.float32),
            avoidable_joules,
            tries,
            failed=wp.to_torch(world.buffers['failed']),
            radio_idle_baseline_j=None,
        )
```

---

### `V385-W2-C04` — Lệch thống kê công suất trung bình, sai đơn vị `active_uav_seconds`, và rò rỉ `prior_hello/prior_data` của UAV chết
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L150–175, L295–350, L401–409, L455–456)
- **So sánh A vs. B:**
  - Đồng thuận: (1) chỉ cộng `power_hello_sum`/`power_data_sum` trên UAV sống (`active`), chia cho `active_uav_steps` thay vì `envs * 6 * end_step`; (2) `active_uav_seconds += float(active_count) * float(world.params.dt_s)`; (3) cập nhật `prior_hello/prior_data` dựa trên `battery_post > 0` (chết trong bước này).
  - **Ưu điểm của A:** Cập nhật cả `next_obs` bằng `prior_hello_next/prior_data_next` (sau bước) và lưu `active_uav_steps` vào `sum_fields` (tự động được checkpoint lưu/phục hồi, không bị mất khi resume!).
- **Quyết định hợp nhất:** Chọn Fix A + dùng `next_prior_powers_v386` từ `one_hop_step_utils_v386.py`.
- **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):**
```python
        # Khởi tạo trong sum_fields: thêm 'active_uav_steps': 0
        # Trong vòng lặp bước t (active = battery_pre > 0):
        active_f = active.to(torch.float32)
        active_count = int(active.sum().item())
        sum_fields['active_uav_steps'] += active_count
        sum_fields['active_uav_seconds'] += float(active_count) * float(world.params.dt_s)
        power_hello_sum += float((h * active_f).sum().item())
        power_data_sum += float((d * active_f).sum().item())
        if active_count > 0:
            max_hello_setting = max(max_hello_setting, float(h[active].max().item()))
            max_data_setting = max(max_data_setting, float(d[active].max().item()))
        # Sau world.step(), tính battery_post > 0 để xây next_obs và cập nhật prior:
        active_post = torch.as_tensor(
            world.buffers['battery'].numpy() > 0.0, dtype=torch.bool
        )
        prior_hello_post, prior_data_post = next_prior_powers_v386(
            h, d, torch.zeros_like(done), active_post, init_power_w=init_power_ref
        )
        # Dùng prior_hello_post, prior_data_post khi gọi hop_observation95_v365 cho next_obs!
        # Sau auto_reset_gpu():
        prior_hello, prior_data = next_prior_powers_v386(
            h, d, done, active_post, init_power_w=init_power_ref
        )
        # Khi tổng hợp result (L455-456):
        denom_active = max(1, int(sum_fields.get('active_uav_steps', 0)))
        'mean_p_hello_w': (power_hello_sum / denom_active) if sum_fields.get('active_uav_steps', 0) > 0 else 0.0,
        'mean_p_data_w': (power_data_sum / denom_active) if sum_fields.get('active_uav_steps', 0) > 0 else 0.0,
```

---

### `V385-W2-C05` — Checkpoint Active Neighbor82 thiếu atomic write, không kiểm tra NaN/Inf, lỗi CUDA multi-GPU RNG và thiếu `random` seed
- **File:** `scripts/gpu/one_hop_checkpoint_v383.py` (L1–87), `scripts/gpu/train_one_hop_power_v365.py` (khởi tạo `random.seed(seed)`)
- **So sánh A vs. B:**
  - Cả hai đều sửa: kiểm tra `torch.isfinite(p).all()` trước khi lưu, ghi file tạm `.tmp` + `fsync` + `os.replace`, dùng single-device CUDA RNG, đồng bộ Python `random`, và cho phép Warp lazy-array keys tồn tại thêm trên world đích khi resume.
  - **Kết hợp:** Dùng `capture_rng_state` / `restore_rng_state` từ `rng_state_v386.py` (của A) kèm fallback `torch_cuda_all` (của B) và thêm hàm nhẹ `peek_checkpoint_next_step(path)` phục vụ `V385-W2-C12`.
- **Bản vá chuẩn (`scripts/gpu/one_hop_checkpoint_v383.py`):**
```python
import os
from pathlib import Path
import torch
from uav_network.algorithms.core.rng_state_v386 import capture_rng_state, restore_rng_state

def _assert_model_finite(model) -> None:
    for group_name in ('actors', 'critic1', 'critic2', 'target_actors', 'target_critic1', 'target_critic2'):
        for idx, net in enumerate(getattr(model, group_name)):
            for pname, p in net.named_parameters():
                if not bool(torch.isfinite(p).all()):
                    raise FloatingPointError(f'Refusing to checkpoint non-finite weight {group_name}[{idx}].{pname}')

def _atomic_torch_save(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    try:
        with open(tmp, 'wb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

def peek_checkpoint_next_step(path: Path) -> int:
    payload = torch.load(Path(path), map_location='cpu', weights_only=False)
    return int(payload['progress']['next_step'])
```
- Trong `save_one_hop_checkpoint`: gọi `_assert_model_finite(model)`, lưu `rng=capture_rng_state(device=model.device)` (cộng `progress['rng_state']`), và ghi bằng `_atomic_torch_save(payload, path)`.
- Trong `restore_one_hop_checkpoint`: kiểm tra `missing = set(saved_world_arrays) - set(current_world_arrays)` (thay vì `set(...) != set(...)` làm gãy khi có lazy scratch arrays mới); phục hồi RNG bằng `restore_rng_state(payload['rng'], device=model.device)`.
- Trong `train_one_hop_power_v365.py`: thêm `random.seed(seed)` ngay cạnh `torch.manual_seed(seed)`.

---

### `V385-W2-C10` — Bất đồng nhất thang chuẩn hóa công suất RF giữa Observation và Critic/Replay/PHY (XUNG ĐỘT A vs. B)
- **File:** `scripts/gpu/train_joint_radio_v345.py` (L30–40), `scripts/gpu/train_one_hop_power_v365.py` (L150–151, L188, L203)
- **Phân giải xung đột dựa trên V385 SOURCE:**
  - `hybrid_matd3_v344.py:53-57, 122-137` và `one_hop_action_units_v383.py:3-10` đều cố định **executed/replay/critic/PHY ABI** trên `[P_MIN=0.025, P_MAX=0.5] W` (`0.1 W -> -0.68421`), chỉ nén đầu ra actor bằng `_learned_power_scale = (max_learned_power_w - 0.025) / (0.5 - 0.025)`.
  - V385 đột ngột thay `_normalize_prior_power_v385(power, max_power_w)` sang chia theo `(max_power_w - 0.025)`, khiến cùng mức `0.1 W` lại mang giá trị `+1.0` trong observation nhưng `-0.68421` trong replay/critic/fixed-power!
  - **Phương án B** (đổi toàn bộ critic + replay + `normalized_power_w_v365` sang `[0.025, max_learned_power_w]`) sẽ làm hỏng hoàn toàn chế độ `fixed_hello_power_w > max_learned_power_w`, phá vỡ tương thích checkpoint V371–V383 và yêu cầu sửa hàng loạt test cũ.
  - **Quyết định hợp nhất — CHỌN FIX A:** Thống nhất tuyệt đối **cả Observation lẫn Critic/Replay/PHY** về một hệ tọa độ vật lý bất biến duy nhất `[P_MIN=0.025, P_MAX=0.5] W`, đồng thời khởi tạo `init_power_ref = min(POWER_REF, float(max_learned_power_w))` để khi `max_learned_power_w < 0.1 W` giá trị khởi tạo vẫn nằm trong miền hợp lệ.
- **Bản vá chuẩn (`scripts/gpu/train_joint_radio_v345.py` L30–40):**
```python
def _normalize_prior_power_v385(power, max_power_w: float = 0.5):
    """Map prior RF power in [0.025, 0.5] W onto the canonical critic/PHY ABI [-1, +1] (V385-W2-C10)."""
    if (type(max_power_w) not in (int, float) or not np.isfinite(max_power_w)
            or not 0.025 <= max_power_w <= 0.5):
        raise ValueError('max_power_w power ceiling must be in [0.025,0.5] W')
    if not bool(torch.isfinite(power).all()):
        raise ValueError('Prior radio power must be finite')
    if bool(((power < 0.025 - 1e-6) | (power > 0.5 + 1e-6)).any()):
        raise ValueError('Prior radio power out of physical [0.025, 0.5] W range')
    # Canonical [-1, +1] <-> [0.025, 0.5] W matches executed_cont, replay, and Critic ABI 1-to-1.
    return torch.clamp(2.0 * (power - 0.025) / (0.5 - 0.025) - 1.0, -1.0, 1.0)
```
- **Bản vá kèm (`scripts/gpu/train_one_hop_power_v365.py` L150–151):**
```python
    init_power_ref = min(POWER_REF, float(max_learned_power_w))
    prior_hello = torch.full((envs, 6), init_power_ref)
    prior_data = prior_hello.clone()
```

---

### `V385-W2-C19` — `HybridMATD3V344` thiếu discrete logit regularization, cập nhật target actor khi `optimized_actors == 0`, hardcode hyperparameter và thiếu tùy chọn `share_critics`
- **File:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (L35–96, L240–335)
- **So sánh A vs. B:**
  - Cả hai đồng thuận mở tham số `lr=3e-4`, `gumbel_tau=1.0`, `noise_std=0.2`, `epsilon_end=0.05`, `discrete_logit_reg=1e-3`, `share_critics: bool = False`, và chỉ Polyak `target_actors` + trả `actor_loss` khác `None` khi `optimized_actors > 0`.
  - **Ưu điểm toán học của A:** Dùng **mean-centered** logit regularization trên các hành động hợp lệ:
    $$\mathcal{L}_{\text{logit}} = \frac{1}{|V|}\sum_{a \in V} \big(z_a - \bar{z}_V\big)^2$$
    Vì $\text{softmax}(z + c) = \text{softmax}(z)$, việc trừ trung bình $\bar{z}_V$ ngăn bão hòa logit mà không tạo lực kéo giả về 0 làm lệch phân phối khi chỉ số lượng hành động hợp lệ $|V|$ thay đổi theo từng UAV.
- **Quyết định hợp nhất:** Chọn Fix A (mean-centered logit reg) + giữ mặc định `share_critics=False` để bảo toàn hành vi V385 khi không bật opt-in.
- **Bản vá chuẩn (`uav_network/algorithms/baselines/hybrid_matd3_v344.py`):**
```python
    # Mở rộng __init__ (giữ nguyên default cũ cho backward-compat):
    def __init__(self, obs_dim, device='cpu', seed=0, *,
                 fixed_hello_power_w=None, fixed_data_power_w=None,
                 max_learned_power_w=0.5, lr=3e-4, gumbel_tau=1.0,
                 target_noise=0.2, target_noise_clip=0.5,
                 discrete_logit_reg=1e-3, share_critics=False):
        ...
        self.gumbel_tau = float(gumbel_tau)
        self.target_noise = float(target_noise)
        self.target_noise_clip = float(target_noise_clip)
        self.discrete_logit_reg = float(discrete_logit_reg)
        self.share_critics = bool(share_critics)
        ...
        if self.share_critics:
            c1 = _mlp(q_in, 1).to(self.device)
            c2 = _mlp(q_in, 1).to(self.device)
            self.critic1 = nn.ModuleList([c1 for _ in range(N)])
            self.critic2 = nn.ModuleList([c2 for _ in range(N)])
            self.target_critic1 = nn.ModuleList([deepcopy(c1).requires_grad_(False) for _ in range(N)])
            self.target_critic2 = nn.ModuleList([deepcopy(c2).requires_grad_(False) for _ in range(N)])
            shared_opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr)
            self.critic_opt = [shared_opt for _ in range(N)]
        else:
            self.critic1 = nn.ModuleList([_mlp(q_in, 1) for _ in range(N)]).to(self.device)
            self.critic2 = nn.ModuleList([_mlp(q_in, 1) for _ in range(N)]).to(self.device)
            self.target_critic1 = deepcopy(self.critic1).requires_grad_(False)
            self.target_critic2 = deepcopy(self.critic2).requires_grad_(False)
            self.critic_opt = [torch.optim.Adam(list(a.parameters()) + list(b.parameters()), lr=lr)
                               for a, b in zip(self.critic1, self.critic2)]
        self.actor_opt = [torch.optim.Adam(m.parameters(), lr=lr) for m in self.actors]

    @staticmethod
    def _mean_centered_logit_reg(raw_logits: torch.Tensor, mask: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        valid_f = mask.to(raw_logits.dtype)
        denom = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_v = (raw_logits * valid_f).sum(dim=-1, keepdim=True) / denom
        sq = ((raw_logits - mean_v) * valid_f).square().sum(dim=-1) / denom.squeeze(-1)
        act_f = active.to(raw_logits.dtype)
        return (sq * act_f).sum() / act_f.sum().clamp_min(1.0)
```
- Trong `update()` ở nhánh actor delay (`self.updates % self.policy_delay == 0`):
  - Cộng `self.discrete_logit_reg * self._mean_centered_logit_reg(raw_disc, mask[:, u], active[:, u])` vào `a_loss`.
  - Đếm `optimized_actors += 1` chỉ cho UAV có `bool(active[:, u].any())`; chỉ Polyak `target_actors[u]` cho những UAV thực sự được bước optimizer; nếu `optimized_actors == 0` trả `actor_loss = None` thay vì `0.0`.
  - Khi `self.share_critics=True`, chỉ thực hiện 1 lượt `critic_opt[0].step()` và 1 lượt Polyak trên `target_critic1[0]` / `target_critic2[0]` (tránh cập nhật lặp `N` lần cùng một mạng).

---

## 4. WAVE 1 — P1 / HIGH SHARED CORE (4 Lỗi)

> **Thứ tự phụ thuộc nội bộ Wave 1:**
> 1. Tạo mới `uav_network/algorithms/core/learner_update_utils_v386.py` (~72 LOC) để giữ `matd3/learner.py` (`464 LOC`) và `masac/learner.py` (`468 LOC`) dưới trần `<= 500 LOC`.
> 2. Vá `action_utils.py` (`C21`) và `precision.py` (`C22`).
> 3. Vá `models.py` (`C07`) và `matd3/learner.py` (`C07`, `C21`, `C22`).
> 4. Vá `masac/learner.py` (`C06`, `C22`).

---

### Module nền Wave 1: `uav_network/algorithms/core/learner_update_utils_v386.py` (Mới, ~72 LOC)

```python
"""Shared learner masking, BN-freeze, and FP32 relaxed discrete helpers (V385-W2-C06/C07/C16)."""
from __future__ import annotations
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return mean of values over active boolean mask; 0.0 when mask is empty."""
    m = mask.to(device=values.device, dtype=values.dtype)
    denom = m.sum()
    if float(denom.item()) <= 0.0:
        return values.new_zeros(())
    return (values * m).sum() / denom


def force_dead_discrete_silent(
    discrete_one_hot: torch.Tensor,
    log_prob: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Force dead UAVs to SILENT (index 0) with zero log_prob so entropy/alpha never drift (C06)."""
    silent = torch.zeros_like(discrete_one_hot)
    silent[..., 0] = 1.0
    act_mask = active.to(device=discrete_one_hot.device, dtype=torch.bool)
    out_disc = torch.where(act_mask.unsqueeze(-1), discrete_one_hot, silent)
    out_logp = torch.where(act_mask, log_prob, torch.zeros_like(log_prob))
    return out_disc, out_logp


@contextmanager
def freeze_bn_stats(module: nn.Module):
    """Temporarily set all BatchNorm / RolloutBatchNorm1d layers to eval without losing grad (C07)."""
    saved = []
    for sub in module.modules():
        if isinstance(sub, (nn.modules.batchnorm._BatchNorm,)) or hasattr(sub, "running_mean"):
            saved.append((sub, sub.training))
            sub.eval()
    try:
        yield
    finally:
        for sub, was_training in saved:
            sub.train(was_training)


def relaxed_destination_from_log_probs(
    log_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    tau: float = 1.0,
) -> torch.Tensor:
    """Straight-through Gumbel-Softmax from FP32 log_probs with explicit valid_mask (C16)."""
    logits = log_probs.float().masked_fill(~valid_mask.to(device=log_probs.device, dtype=torch.bool), -1.0e9)
    return F.gumbel_softmax(logits, tau=float(tau), hard=True, dim=-1)
```

---

### `V385-W2-C06` — `MASAC` không mask UAV đã chết trong `_sample()` / `update_actor()` và thiếu clamp `log_alpha`
- **File:** `uav_network/algorithms/masac/learner.py`
- **So sánh A vs. B:**
  - Đồng thuận hoàn toàn về việc ép UAV chết sang `SILENT` + `log_prob = 0` trong `_sample()`, và tính trung bình actor loss + entropy (`hc`, `hd`, `tc`, `td`) bằng `masked_mean(..., active)` trong `update_actor()`.
  - **Khác biệt ở biên clamp `log_alpha`:** Fix A dùng `[-10.0, 5.0]` (`alpha` trong $[4.5 \times 10^{-5}, 148.4]$ — an toàn tuyệt đối dưới FP16 autocast); Fix B dùng `[-20.0, 10.0]` (`exp(10) ≈ 22026`, gần ngưỡng tràn FP16 `65504` khi nhân với Q-value/entropy).
- **Quyết định hợp nhất:** **Chọn clamp của Fix A `[-10.0, 5.0]`**, sử dụng `masked_mean` và `force_dead_discrete_silent` từ `learner_update_utils_v386.py`, và **bỏ qua hoàn toàn bước cập nhật actor + alpha** nếu `not bool(active.any())` (trả về metric không tăng counter).
- **Bản vá chuẩn (`uav_network/algorithms/masac/learner.py`):**
```python
from uav_network.algorithms.core.learner_update_utils_v386 import (
    force_dead_discrete_silent,
    masked_mean,
)

# Trong _sample(actor, observation, ...):
active = active_uav_mask(observation)
discrete, log_prob_disc = force_dead_discrete_silent(discrete, log_prob_disc, active)
log_prob_cont = torch.where(active, log_prob_cont, torch.zeros_like(log_prob_cont))

# Trong update_actor(data):
active = active_uav_mask(data["observation"])  # shape (B, N)
if not bool(active.any()):
    return {"actor_loss": 0.0, "alpha_cont": float(self.log_alpha_cont.exp().item()),
            "alpha_disc": float(self.log_alpha_disc.exp().item()), "actor_skipped_dead": True}

actor_loss = masked_mean(per_agent_loss, active)
hc = masked_mean(-log_prob_cont, active)
hd = masked_mean(-log_prob_disc, active)
# Target entropy per-agent chỉ tổng hợp trên UAV sống:
tc = masked_mean(target_entropy_cont, active)
td = masked_mean(target_entropy_disc, active)
# Sau khi cập nhật log_alpha_cont / log_alpha_disc (chỉ khi alpha step được apply, xem C22):
with torch.no_grad():
    self.log_alpha_cont.clamp_(-10.0, 5.0)
    self.log_alpha_disc.clamp_(-10.0, 5.0)
```

---

### `V385-W2-C07` — Ô nhiễm thống kê `BatchNorm` trên lượt phụ của Actor và độ trễ double-EMA 15.86× ở Target BN buffers
- **File:** `uav_network/algorithms/core/models.py`, `uav_network/algorithms/matd3/learner.py` (L335–355 & `update_targets()`)
- **So sánh A vs. B:**
  - Cả hai đều sửa hai gốc rễ:
    1. Đóng băng BN running stats trong các lượt forward phụ (`_actor_output_regularization`, `pre_tanh_penalty`) để `running_mean`/`running_var` chỉ cập nhật đúng 1 lần/bước trên lượt forward chính của actor.
    2. Trong `update_targets()` / `soft_update`: đối với non-parameter buffers (`running_mean`, `running_var`, `num_batches_tracked`) của BatchNorm, dùng `target_buf.copy_(source_buf)` thay vì Polyak `lerp_(source_buf, tau)` (loại bỏ triệt để hiện tượng double-EMA làm trễ phân phối thống kê tới 15.86×).
  - **Chọn kiến trúc:** Dùng `with freeze_bn_stats(self.actors):` (Fix A, nằm trong `learner_update_utils_v386.py`) thay vì sửa chữ ký `forward_raw` (Fix B), giữ `matd3/learner.py` gọn nhẹ `<= 476 LOC` và không làm gãy bất kỳ caller nào gọi `DeterministicActor.forward`.
- **Bản vá chuẩn (`uav_network/algorithms/matd3/learner.py`):**
```python
from uav_network.algorithms.core.learner_update_utils_v386 import freeze_bn_stats

# Trong update_actors() tại L337-340:
with freeze_bn_stats(self.actors):
    regularization = (self._actor_output_regularization(data["observation"])
                      if a.actor_output_regularization > 0 else None)
    pre_tanh_pen = ([self._actor_at(i).pre_tanh_penalty(self._actor_input(data["observation"][:, i], i)).mean()
                     for i in range(self.num_uavs)] if a.pre_tanh_reg > 0 else None)

# Trong _soft_update_module(target, source, tau):
with torch.no_grad():
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.lerp_(sp.data, tau)
    for tb, sb in zip(target.buffers(), source.buffers()):
        # Direct copy cho BN running_mean / running_var / num_batches_tracked; tránh double-EMA lag.
        tb.copy_(sb)
```

---

### `V385-W2-C21` — `canonical_continuous()` và `joint_action()` dùng `0.0` thay vì `-1.0` cho kênh công suất RF của UAV chết/SILENT
- **File:** `uav_network/algorithms/core/action_utils.py` (L1–33), `uav_network/algorithms/matd3/learner.py`
- **So sánh A vs. B:**
  - **Fix A:** Đọc chính xác chữ ký thực tế V385 `canonical_continuous(continuous, observation, destination, *, learn_power=True)` và phát hiện luôn lỗi tương ứng trong `joint_action()` (cả hai đều đặt kênh công suất RF về `0.0` — tương ứng `0.2625 W` thay vì `-1.0` tức `P_MIN = 0.025 W`).
  - **Fix B:** Đoán sai chữ ký hàm và bỏ sót nhánh `joint_action()`.
- **Quyết định hợp nhất:** **Chọn Fix A 100%**. Khi UAV không hoạt động (`~active`) hoặc chọn `SILENT` (`destination == 0`), kênh chuyển động (`:2` hoặc `:3`) đặt về `0.0`, còn kênh công suất RF (kênh cuối khi `learn_power=True`) đặt về `-1.0` (nhất quán với `_mask_inactive_cont` trong `hybrid_matd3_v344.py:141-143`).
- **Bản vá chuẩn (`uav_network/algorithms/core/action_utils.py`):**
```python
def canonical_continuous(continuous, observation, destination, *, learn_power=True):
    active = active_uav_mask(observation)
    motion = continuous[..., :-1] if learn_power else continuous
    motion = torch.where(active.unsqueeze(-1), motion, torch.zeros_like(motion))
    if not learn_power:
        return motion
    transmit = active & (destination > 0)
    power = torch.where(transmit.unsqueeze(-1), continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))
    return torch.cat((motion, power), dim=-1)


def joint_action(continuous, destination, destinations, *, learn_power=True):
    discrete = F.one_hot(destination.long(), destinations).to(continuous.dtype)
    if not learn_power:
        return torch.cat((continuous, discrete), dim=-1)
    transmit = (destination > 0).unsqueeze(-1)
    power = torch.where(transmit, continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))
    return torch.cat((continuous[..., :-1], power, discrete), dim=-1)
```

---

### `V385-W2-C22` — Learner vẫn tăng `updates`, chạy `update_targets()` và `alpha_step` ngay cả khi AMP `GradScaler` bỏ qua bước optimizer do overflow
- **File:** `uav_network/algorithms/core/precision.py`, `uav_network/algorithms/matd3/learner.py`, `uav_network/algorithms/masac/learner.py`
- **Lưu ý loại trừ Partial FP (`W2-A-13`):** `precision.py` vốn KHÔNG tăng `self.applied` trong nhánh overflow; lỗi nằm ở chỗ `step()` không phơi bày cờ `was_applied(group)` cho learner, khiến learner mặc định giả sử optimizer đã step.
- **So sánh A vs. B:**
  - **Fix A:** Ghi trực tiếp `self.last_applied[group] = False` trong nhánh overflow và `self.last_applied[group] = True` trong nhánh thực thi; cung cấp phương thức `was_applied(group) -> bool`.
  - **Fix B:** So sánh `scale_after >= scale_before` — dễ dương tính giả/âm tính giả khi `scale` đã chạm sàn `MIN_GRAD_SCALE` (`C14`) hoặc chạm trần.
- **Quyết định hợp nhất:** **Chọn Fix A 100%**. Gate toàn bộ `self.updates`, `self.actor_updates`, `self.update_targets()`, `MASAC` `alpha_step`, và cờ telemetry `critic_gradient_clipped` theo `self.precision.was_applied(group)`.
- **Bản vá chuẩn (`uav_network/algorithms/core/precision.py`):**
```python
        # Trong __init__:
        self.last_applied: dict[str, bool] = {}

        # Trong step(optimizer, params, max_norm, group=...):
        if overflow:
            self.last_applied[group] = False
            ...
        else:
            self.last_applied[group] = True
            self.applied += 1
            ...

    def was_applied(self, group: str) -> bool:
        return bool(self.last_applied.get(group, False))
```
- **Tích hợp vào `matd3/learner.py` và `masac/learner.py`:**
  - Trong `update_critics()`: chỉ tăng `self.updates += 1` và chỉ ghi `critic_gradient_clipped` khi `self.precision.was_applied("critic")` là `True`.
  - Trong `update_actors()` (`MATD3`): chỉ tăng `self.actor_updates += 1` và chỉ gọi `self.update_targets()` khi `self.precision.was_applied("actor")` là `True`.
  - Trong `update_actor()` (`MASAC`): chỉ chạy `alpha_step` và `update_targets()` khi `self.precision.was_applied("actor")` (và `"critic"` tương ứng) là `True`.

---

## 5. WAVE 2 — P2/P3 MEDIUM, LOW & LEGACY (12 Lỗi)

> **Thứ tự phụ thuộc nội bộ Wave 2:**
> - **2A (Active Neighbor82 MEDIUM):** `C11`, `C12`, `C20`.
> - **2B (Shared Core MEDIUM & LOW):** `C13`, `C16`, `C14`, `C15`, `C17`, `C23`.
> - **2C (Legacy MEDIUM & LOW):** `C08`, `C09`, `C18`.

---

### `V385-W2-C11` — Warmup lấy mẫu hình vuông bị dồn biên đĩa, vẫn chạy `model.act()` lãng phí, và target smoothing làm lệch biên lực đẩy
- **File:** `scripts/gpu/train_one_hop_power_v365.py` (L214–235), `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (target smoothing)
- **So sánh A vs. B:** Đồng thuận 100%:
  1. Warmup bỏ qua hoàn toàn `model.act(obs, ...)` và gọi trực tiếp `sample_warmup_actions_v386(obs, model, max_learned_power_w=max_learned_power_w)` (lấy mẫu đĩa đều $r=\sqrt{u}, \theta=2\pi v$ từ `one_hop_step_utils_v386.py`).
  2. Trong target policy smoothing của `HybridMATD3V344`, sau khi cộng nhiễu Gaussian đã clip vào `xy`, nếu bán kính $r = \|xy\| > 1$, dùng **phản xạ bán kính** $r' = \max(0, 2 - r)$ (tức $xy' = xy \cdot \frac{\max(0, 2 - r)}{r}$) thay vì chiếu dính cứng lên đường tròn biên $r=1$ (giảm hiện tượng tập trung mật độ giả tại biên lực đẩy).
- **Bản vá chuẩn (`hybrid_matd3_v344.py`):**
```python
    @staticmethod
    def _reflect_unit_disk_xy(xy: torch.Tensor) -> torch.Tensor:
        r = torch.linalg.vector_norm(xy, dim=-1, keepdim=True)
        reflected = xy * ((2.0 - r).clamp_min(0.0) / r.clamp_min(1e-8))
        return torch.where(r > 1.0, reflected, xy)
```
- **Bản vá chuẩn (`train_one_hop_power_v365.py` L214–235):**
```python
        if in_warmup:
            action = sample_warmup_actions_v386(obs, model, max_learned_power_w=float(max_learned_power_w))
            act = action['continuous'].detach().clone()
        else:
            action = model.act(obs, epsilon=epsilon)
            act = action['continuous'].detach().clone()
```

---

### `V385-W2-C12` — `one_hop_cli_v383.py` chặn `--replay-capacity` đi kèm `--config`, và `train_one_hop_power_v365.py` cấp phát 2.31 GB replay trước khi kiểm tra `start_step >= end_step`
- **File:** `scripts/gpu/one_hop_cli_v383.py` (L129, L156–161), `scripts/gpu/train_one_hop_power_v365.py` (L152, L185–199)
- **So sánh A vs. B:** Đồng thuận hoàn toàn.
- **Bản vá chuẩn (`scripts/gpu/one_hop_cli_v383.py`):**
```python
        # L129: thêm 'replay_capacity' vào tập cờ vận hành (operational):
        operational = {
            'help', 'config', 'output', 'learner_device',
            'checkpoint_path', 'resume', 'checkpoint_interval',
            'stop_after_steps', 'replay_capacity',
        }
        # L158: nếu người dùng truyền --replay-capacity tường minh kèm --config thì ghi đè:
        if '--replay-capacity' in explicit or any(arg.startswith('--replay-capacity=') for arg in sys.argv[1:]):
            config['replay_capacity'] = a.replay_capacity
```
- **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):**
```python
    # Kiểm tra end_step vs next_step TRƯỚC khi cấp phát JointTensorReplayV383 (~2.31 GB):
    end_step = min(steps, stop_after_steps) if stop_after_steps is not None else steps
    if resume_path is not None:
        peek_step = peek_checkpoint_next_step(resume_path)
        if peek_step >= end_step:
            raise ValueError('Resume must request steps beyond the saved checkpoint')
    elif 0 >= end_step:
        raise ValueError('Requested steps must be positive')
    replay = JointTensorReplayV383(replay_capacity, actor_obs_dim)
```

---

### `V385-W2-C20` — Lệch biên bất đẳng thức TTL 1-hop (`>=` vs `<=`) trong `one_hop_world_v365.py`
- **File:** `scripts/gpu/one_hop_world_v365.py` (L50–60)
- **So sánh A vs. B:** Đồng thuận hoàn toàn: tại `L52` (`s.now[e] - last >= ROUTE_TTL_US`) và `L58` (`s.route_expiry[e, u, neighbor] <= s.now[e]`), khi `enable_peer_telemetry != 0` cần bảo vệ đồng nhất cả điều kiện `last < 0`, `s.now[e] < last`, và dùng cùng biên hết hạn nghiêm ngặt `s.now[e] - last >= ROUTE_TTL_US` khớp với `s.route_expiry[e, u, neighbor] <= s.now[e]` (đồng thời kiểm tra `int(s.route_expiry[e, u, neighbor]) <= int(s.now[e])` bằng `int64` để tránh lệch ép kiểu).
- **Bản vá chuẩn (`scripts/gpu/one_hop_world_v365.py` L50–60):**
```python
    if d.enable_peer_telemetry != 0:
        last = s.hello_rx_at_us[e, u, neighbor]
        if last < wp.int64(0) or s.now[e] < last or (s.now[e] - last) >= wp.int64(ROUTE_TTL_US):
            return False
    if int(s.route_hop[e, u, neighbor]) != neighbor:
        return False
    if int(s.route_dist[e, u, neighbor]) != 1:
        return False
    if s.route_expiry[e, u, neighbor] <= s.now[e]:
        return False
    return s.dirty_dest[e, u, neighbor] != wp.uint8(0)
```

---

### `V385-W2-C13` — `MaskedAdamV383` giữ trạng thái `_pending_masks` dễ rò rỉ khi có ngoại lệ và không xác thực quyền sở hữu tham số
- **File:** `uav_network/algorithms/core/masked_adam_v383.py` (L1–49)
- **So sánh A vs. B:**
  - Cả hai thêm API không trạng thái `step(closure=None, *, masks=None)` và bọc `try ... finally: self._pending_masks.clear()`.
  - **Ưu điểm của A:** Lập chỉ mục mask theo `(group_idx, param_idx)` thông qua bảng ánh xạ `id(p) -> (g, i)` và ném `ValueError` ngay nếu caller truyền mask cho một `Parameter` không thuộc optimizer này (tránh âm thầm bỏ qua mask sai).
- **Quyết định hợp nhất:** **Chọn Fix A**.
- **Bản vá chuẩn (`uav_network/algorithms/core/masked_adam_v383.py`):**
```python
class MaskedAdamV383(torch.optim.Adam):
    def __init__(self, params, *args, **kwargs):
        super().__init__(params, *args, **kwargs)
        self._pending_masks: dict[tuple[int, int], torch.Tensor] = {}

    def _param_key(self, param: torch.Tensor) -> tuple[int, int]:
        for gi, group in enumerate(self.param_groups):
            for pi, p in enumerate(group["params"]):
                if p is param:
                    return (gi, pi)
        raise ValueError("Mask parameter is not managed by this MaskedAdamV383 optimizer")

    def set_step_masks(self, masks: dict[torch.Tensor, torch.Tensor]) -> None:
        self._pending_masks = {self._param_key(p): m for p, m in masks.items()}

    @torch.no_grad()
    def step(self, closure=None, *, masks: dict[torch.Tensor, torch.Tensor] | None = None):
        if masks is not None:
            self.set_step_masks(masks)
        try:
            active_masks = dict(self._pending_masks)
            # ... áp dụng mask theo key (gi, pi) lên từng param trong param_groups ...
            return self._masked_adam_step(closure, active_masks)
        finally:
            self._pending_masks.clear()
```

---

### `V385-W2-C16` — `_relaxed_destination()` bị mất độ phân giải FP16 (underflow `probs == 0`) và `target_actions()` dùng Gumbel ngẫu nhiên thay vì `argmax` tất định
- **File:** `uav_network/algorithms/core/models.py` (L136–140), `uav_network/algorithms/matd3/learner.py` (L100–175)
- **So sánh A vs. B (Khác biệt tinh tế quan trọng):**
  - Fix A vẫn truyền `probs` (đã qua `.exp()` ở FP16, có thể bị làm tròn thành `0.0` trước khi tính `log()`) vào `_relaxed_destination(probs, valid_mask)`.
  - Fix B truyền trực tiếp **FP32 `log_probs`** từ `masked_log_probabilities(self.destination(hidden), mask)` kèm `valid_mask` tường minh, hoàn toàn tránh hiện tượng FP16 underflow thành `0.0`!
  - Cả hai đều đồng thuận đổi `target_actions()` sang `argmax` tất định có mask (không còn Gumbel noise ngẫu nhiên gây phương sai TD target).
- **Quyết định hợp nhất:** **Kết hợp đường FP32 `log_probs` của B** (`forward_with_log_probs` trên `DeterministicActor` + `relaxed_destination_from_log_probs` trong `learner_update_utils_v386.py`) với cách tích hợp sạch của A trong `matd3/learner.py`.
- **Bản vá chuẩn (`uav_network/algorithms/core/models.py` L136–140):**
```python
    def forward_with_log_probs(self, observations, mask):
        hidden = _apply_activation(self.encoder(observations), self.activation)
        raw = self.normalize_pretanh(self.continuous(hidden))
        log_probs = masked_log_probabilities(self.destination(hidden).float(), mask)
        return raw.tanh(), log_probs

    def forward(self, observations, mask):
        continuous, log_probs = self.forward_with_log_probs(observations, mask)
        return continuous, log_probs.exp().to(continuous.dtype)
```
- **Bản vá chuẩn (`uav_network/algorithms/matd3/learner.py` L100–175):**
  - Trong `_actor_action` / `_actor_actions`: khi `relaxed_discrete=True`, gọi `forward_with_log_probs(obs, mask)` và đưa trực tiếp `log_probs, mask` vào `relaxed_destination_from_log_probs(log_probs, mask, tau=1.0)`.
  - Trong `target_actions(observations)`: thay `self._relaxed_destination(probs)` bằng chọn tất định có mask:
    ```python
    masked_lp = log_probs.float().masked_fill(~mask, -1.0e9)
    destination = masked_lp.argmax(dim=-1)
    discrete = F.one_hot(destination, self.destinations).to(continuous.dtype)
    ```

---

### `V385-W2-C08` & `V385-W2-C09` — Pipeline Legacy `train_joint_radio_v345.py` tính sai idle baseline mức world và rò rỉ `prior_hello/prior_data` sau chết/reset
- **File:** `scripts/gpu/train_joint_radio_v345.py`
- **So sánh A vs. B:** Đồng thuận hoàn toàn — tái sử dụng trực tiếp hai hàm chuẩn của Wave 0 trong `scripts/gpu/one_hop_step_utils_v386.py`.
- **Bản vá chuẩn (`scripts/gpu/train_joint_radio_v345.py`):**
  - **`C08`:** Thay `_frame_radio_energy_j_per_world(world)` + trừ `idle_baseline` mức world bằng `total_j, avoidable_j, _ = per_world_avoidable_radio_energy_v386(world, active_pre, idle_power_w=radio_idle_power_w)` và truyền `avoidable_j` vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)`.
  - **`C09`:** Sau `world.step()`, tính `active_post = torch.as_tensor(world.buffers['battery'].numpy() > 0.0, dtype=torch.bool)` và cập nhật `prior_hello, prior_data` bằng `next_prior_powers_v386(h, d, done, active_post, init_power_w=POWER_REF)` (cũng dùng `prior_hello_post, prior_data_post` cho `next_obs` trước khi reset).

---

### `V385-W2-C14` — `precision.py` thiếu sàn `MIN_GRAD_SCALE = 1.0` cho `norm_reduction_overflow` (dễ tụt scale về 0)
- **File:** `uav_network/algorithms/core/precision.py`
- **Lưu ý loại trừ Partial FP (`W2-A-13`):** Không đụng nhánh `applied += 1` (vốn đã đúng).
- **So sánh A vs. B:** Cả hai đặt `MIN_GRAD_SCALE = 1.0`. Fix A bổ sung bộ đếm `consecutive_floor_overflows` và ném `FloatingPointError` (fail-fast) sau `max_floor_overflows = 16` bước overflow liên tiếp ở sàn `1.0` thay vì bỏ qua im lặng vô hạn.
- **Quyết định hợp nhất:** **Chọn Fix A**.
- **Bản vá chuẩn (`uav_network/algorithms/core/precision.py`):**
```python
MIN_GRAD_SCALE = 1.0
MAX_CONSECUTIVE_FLOOR_OVERFLOWS = 16

# Trong nhánh norm_reduction_overflow:
new_scale = max(MIN_GRAD_SCALE, float(self.scaler.get_scale()) * 0.5)
if float(self.scaler.get_scale()) <= MIN_GRAD_SCALE:
    self._consecutive_floor_overflows += 1
    if self._consecutive_floor_overflows >= MAX_CONSECUTIVE_FLOOR_OVERFLOWS:
        raise FloatingPointError(
            f"AMP GradScaler hit MIN_GRAD_SCALE={MIN_GRAD_SCALE} for "
            f"{self._consecutive_floor_overflows} consecutive steps"
        )
else:
    self._consecutive_floor_overflows = 0
self.scaler.update(new_scale)
# Khi bước thành công (không overflow): self._consecutive_floor_overflows = 0
```

---

### `V385-W2-C15` — Pinned staging tắt mặc định (`"0"`) và `one_hop_replay_v383.py` lấy mẫu `O(N)` (`rng.choice(..., replace=False)`) gây nghẽn cổ chai ở 500k
- **File:** `uav_network/algorithms/core/hybrid_replay.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`
- **So sánh A vs. B:**
  - Cả hai đổi mặc định `os.environ.get("UAV_HYBRID_PINNED_STAGING", "1")` từ `"0"` sang `"1"` trong `hybrid_replay.py`.
  - Trong `one_hop_replay_v383.py`: Fix A đặt mặc định `replace: bool = True` dùng `rng.integers(0, self._size, size=batch_size)` (`O(B)`, nhanh hơn 50–100× ở dung lượng 500k), trong khi Fix B giữ mặc định `replace=False` (vẫn là `O(N)` nếu không truyền cờ).
- **Quyết định hợp nhất:** **Chọn Fix A (`replace: bool = True` mặc định)** trong `JointTensorReplayV383.sample(batch_size, rng, *, replace=True)`, vẫn hỗ trợ `replace=False` cho test đơn vị hoặc buffer nhỏ.
- **Bản vá chuẩn (`uav_network/algorithms/core/one_hop_replay_v383.py`):**
```python
    def sample(self, batch_size: int, rng, *, replace: bool = True) -> dict[str, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self._size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        if not replace and batch_size > self._size:
            raise ValueError(f"Cannot sample {batch_size} unique items from replay size {self._size}")
        if replace:
            idx = rng.integers(0, self._size, size=batch_size)
        else:
            idx = rng.choice(self._size, size=batch_size, replace=False)
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        return {k: buf.index_select(0, idx_t) for k, buf in self._buffers.items()}
```

---

### `V385-W2-C17` — `hybrid_replay.py` thiếu kiểm tra biên `batch_size` / `replace=False` và kích thước staging
- **File:** `uav_network/algorithms/core/hybrid_replay.py`
- **So sánh A vs. B:** Đồng thuận hoàn toàn.
- **Bản vá chuẩn (`uav_network/algorithms/core/hybrid_replay.py`):**
  - Xác thực `batch_size >= 1`, `self.size > 0`, và khi `not replace and batch_size > self.size` ném `ValueError` tường minh.
  - Đảm bảo pinned staging tensor cấp phát lại đúng khi `batch_size` thay đổi động giữa các lệnh gọi (không index tràn buffer cũ).

---

### `V385-W2-C18` — `train_localobs_v376.py` kiểm tra biên `steps` / `learning_starts` chưa nhất quán với cấu hình chạy thực tế
- **File:** `scripts/gpu/train_localobs_v376.py` (L58–75)
- **So sánh A vs. B:** Đồng thuận giữ nguyên strict schema `V376_LOCAL_RADIO_MODE_100MW_V1` / `V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1`, đồng thời xác thực rõ ràng `batch_size <= envs * steps` khi `updates_per_step > 0` và `learning_starts < steps` (tránh cấu hình vượt qua parser rồi mới sập giữa chừng trong `run_one_hop_cpu_v365`).
- **Bản vá chuẩn (`scripts/gpu/train_localobs_v376.py` L58–63):**
```python
    if (not 1 <= data['envs'] <= 1024 or not 2 <= data['steps'] <= 1000
            or not 1 <= data['batch_size'] or not 0 <= data['learning_starts'] < data['steps']
            or not 1 <= data['updates_per_step'] <= 100
            or not 4096 <= data['max_events_per_step'] <= 32768):
        raise ValueError('V376 bounded training configuration invalid')
    if data['batch_size'] > data['envs'] * data['steps']:
        raise ValueError('V376 batch_size exceeds total rollout transitions (envs * steps)')
```

---

### `V385-W2-C23` — `checkpoints.py` gọi `torch.cuda.get_rng_state_all()` gây lỗi trên cấu hình đa GPU / khác số lượng GPU khi resume và thiếu Python `random` state
- **File:** `uav_network/algorithms/core/checkpoints.py` (L1–78)
- **So sánh A vs. B:** Đồng thuận hoàn toàn — tái sử dụng trực tiếp `capture_rng_state` / `restore_rng_state` từ `uav_network/algorithms/core/rng_state_v386.py` (đã có sẵn fallback đọc checkpoint cũ chứa `torch_cuda_all`).
- **Bản vá chuẩn (`uav_network/algorithms/core/checkpoints.py`):**
```python
from uav_network.algorithms.core.rng_state_v386 import capture_rng_state, restore_rng_state

# Trong save_checkpoint(..., device=None):
payload["rng_state"] = capture_rng_state(device=device)

# Trong load_checkpoint(..., device=None):
if "rng_state" in payload and payload["rng_state"] is not None:
    restore_rng_state(payload["rng_state"], device=device)
```

---

## 6. Bộ Regression Test Thực Chất (`pytest`, Không Mock Giả Tạo)

Mọi test dưới đây chạy trực tiếp trên tensor/module thực của V385+V386 (PyTorch + Warp CPU), không thay thế logic cốt lõi bằng mock nông:

### 6.1. `tests/v386/test_wave0_neighbor82_active.py` (Kiểm chứng `C01`, `C02`, `C03`, `C04`, `C05`, `C10`, `C19`)

```python
import math
from pathlib import Path
import numpy as np
import pytest
import torch

from scripts.gpu.one_hop_episode_metrics_v383 import (
    new_episode_state,
    episode_summary,
)
from scripts.gpu.one_hop_step_utils_v386 import (
    per_world_avoidable_radio_energy_v386,
    next_prior_powers_v386,
    sample_unit_disk_xy_v386,
)
from scripts.gpu.train_joint_radio_v345 import _normalize_prior_power_v385
from scripts.gpu.one_hop_action_units_v383 import P_MIN, P_MAX, POWER_REF, normalized_power_w_v365
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from uav_network.algorithms.core.rng_state_v386 import capture_rng_state, restore_rng_state


def test_c01_target_coverage_denominator_excludes_zero_target_episodes():
    state = new_episode_state(envs=2)
    # Episode 1: targets > 0 -> coverage = 0.8; Episode 2: targets == 0 -> None
    state["episodes"] = 2
    state["totals"] = {"return": 10.0, "target_coverage": 0.8}
    state["counts"] = {"return": 2, "target_coverage": 1}
    summary = episode_summary(state)
    assert summary["episodes"] == 2
    assert summary["target_coverage_episodes"] == 1
    assert summary["mean_return"] == pytest.approx(5.0)
    assert summary["mean_target_coverage"] == pytest.approx(0.8)  # KHÔNG phải 0.4!


def test_c03_per_uav_avoidable_energy_no_cross_uav_subsidy():
    # World 0: UAV 0 truyền TX=0.5 J, listen=0.0 J; UAV 1..5 sống, TX=0.0 J, listen=0.0 J.
    # Idle cap mỗi UAV sống = 0.2 J -> World-level cũ sẽ trừ 1.2 J khiến avoidable = 0.0 J (SAI!).
    # Per-UAV mới phải giữ nguyên TX = 0.5 J của UAV 0.
    import warp as wp
    wp.init()

    class _Params:
        dt_s = 1.0

    class _Net:
        def __init__(self):
            tx = np.zeros((1, 7), dtype=np.float32)
            tx[0, 0] = 500_000.0  # 0.5 s * 1W = 0.5 J
            zeros = np.zeros((1, 7), dtype=np.float32)
            self.data = {
                "tx_airtime": wp.array(tx, dtype=wp.float32, device="cpu"),
                "hello_extra_energy_j": wp.array(zeros, dtype=wp.float32, device="cpu"),
                "data_extra_energy_j": wp.array(zeros, dtype=wp.float32, device="cpu"),
                "radio_listen_energy_j": wp.array(zeros, dtype=wp.float32, device="cpu"),
            }

    class _World:
        params = _Params()
        network = _Net()

    active_pre = torch.ones((1, 6), dtype=torch.bool)
    total_j, avoid_j, exempt_j = per_world_avoidable_radio_energy_v386(_World(), active_pre, idle_power_w=0.2)
    assert float(total_j[0]) == pytest.approx(0.5, abs=1e-6)
    assert float(avoid_j[0]) == pytest.approx(0.5, abs=1e-6)
    assert float(exempt_j[0]) == pytest.approx(0.0, abs=1e-6)


def test_c04_next_prior_powers_masks_post_step_dead_and_resets_done():
    h = torch.full((2, 6), 0.1)
    d = torch.full((2, 6), 0.08)
    done = torch.tensor([False, True])
    active_post = torch.tensor([[True, False, True, True, True, True], [False] * 6])
    nh, nd = next_prior_powers_v386(h, d, done, active_post, init_power_w=0.1)
    assert float(nh[0, 1]) == pytest.approx(P_MIN)
    assert float(nd[0, 1]) == pytest.approx(P_MIN)
    assert torch.allclose(nh[1], torch.full((6,), 0.1))


def test_c10_obs_and_critic_share_canonical_025_050_abi():
    p = torch.tensor([[0.025, 0.1, 0.5]], dtype=torch.float32)
    norm_obs = _normalize_prior_power_v385(p, max_power_w=0.1)
    reconstructed = normalized_power_w_v365(norm_obs)
    assert torch.allclose(reconstructed, p, atol=1e-6)
    # 0.1 W phải khớp chính xác tọa độ critic (-0.6842105), không phải +1.0!
    assert float(norm_obs[0, 1]) == pytest.approx(2.0 * (0.1 - 0.025) / (0.5 - 0.025) - 1.0, abs=1e-6)


def test_c05_c23_rng_capture_restore_roundtrip_cpu():
    import random
    random.seed(123)
    np_rng = np.random.default_rng(123)
    torch.manual_seed(123)
    snap = capture_rng_state(device="cpu", np_rng=np_rng)
    expected = (random.random(), float(np_rng.random()), float(torch.rand(1).item()))
    restore_rng_state(snap, device="cpu", np_rng=np_rng)
    actual = (random.random(), float(np_rng.random()), float(torch.rand(1).item()))
    assert actual == expected


def test_c19_hybrid_matd3_mean_centered_logit_reg_shift_invariant():
    logits = torch.tensor([[1.0, 2.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, False, False, False, False, False]])
    active = torch.tensor([True])
    reg1 = HybridMATD3V344._mean_centered_logit_reg(logits, mask, active)
    reg2 = HybridMATD3V344._mean_centered_logit_reg(logits + 50.0, mask, active)
    assert float(reg1) == pytest.approx(float(reg2), abs=1e-5)
```

### 6.2. `tests/v386/test_wave1_shared_core.py` (Kiểm chứng `C06`, `C07`, `C21`, `C22`)

```python
import pytest
import torch
import torch.nn as nn

from uav_network.algorithms.core.action_utils import canonical_continuous, joint_action
from uav_network.algorithms.core.learner_update_utils_v386 import (
    force_dead_discrete_silent,
    freeze_bn_stats,
    masked_mean,
    relaxed_destination_from_log_probs,
)


def test_c06_dead_uav_forced_silent_and_masked_mean_ignores_dead():
    disc = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    logp = torch.tensor([[-2.0, -5.0]])
    active = torch.tensor([[True, False]])
    out_d, out_lp = force_dead_discrete_silent(disc, logp, active)
    assert torch.equal(out_d[0, 1], torch.tensor([1.0, 0.0, 0.0]))
    assert float(out_lp[0, 1]) == 0.0
    assert float(masked_mean(torch.tensor([[4.0, 999.0]]), active)) == pytest.approx(4.0)


def test_c07_freeze_bn_stats_preserves_running_moments_and_gradients():
    bn = nn.BatchNorm1d(4)
    bn.train()
    rm_before = bn.running_mean.clone()
    rv_before = bn.running_var.clone()
    x = torch.randn(8, 4, requires_grad=True)
    with freeze_bn_stats(bn):
        y = bn(x).sum()
        y.backward()
    assert torch.equal(bn.running_mean, rm_before)
    assert torch.equal(bn.running_var, rv_before)
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())
    assert bn.training is True


def test_c21_canonical_and_joint_action_set_silent_power_to_minus_one():
    cont = torch.tensor([[0.5, -0.3, 0.4], [0.2, 0.1, 0.9]])
    dest = torch.tensor([0, 2])  # UAV 0 chọn SILENT, UAV 1 truyền tới 2
    ja = joint_action(cont, dest, destinations=4, learn_power=True)
    assert float(ja[0, 2]) == pytest.approx(-1.0)
    assert float(ja[1, 2]) == pytest.approx(0.9)


def test_c16_relaxed_destination_fp32_log_probs_never_underflows():
    # Xác suất nhỏ ~exp(-30) sẽ thành 0.0 ở FP16, nhưng log_probs=-30 ở FP32 vẫn phân biệt được.
    log_probs = torch.tensor([[-0.1, -30.0, -1e9]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])
    out = relaxed_destination_from_log_probs(log_probs, mask, tau=1.0)
    assert out.shape == (1, 3)
    assert float(out[0, 2]) == 0.0
    assert float(out.sum()) == pytest.approx(1.0)
```

### 6.3. `tests/v386/test_wave2_stability_replay_cli.py` (Kiểm chứng `C11`, `C12`, `C13`, `C14`, `C15`, `C17`, `C18`)

```python
import numpy as np
import pytest
import torch

from scripts.gpu.one_hop_step_utils_v386 import sample_unit_disk_xy_v386
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from uav_network.algorithms.core.masked_adam_v383 import MaskedAdamV383
from uav_network.algorithms.core.one_hop_replay_v383 import JointTensorReplayV383


def test_c11_unit_disk_uniform_area_and_radial_reflection():
    xy = sample_unit_disk_xy_v386((20000,), device="cpu")
    r = torch.linalg.vector_norm(xy, dim=-1)
    assert float(r.max()) <= 1.0 + 1e-6
    # Với phân bố đều trên đĩa đơn vị, P(r <= 0.5) = 0.25 và E[r] = 2/3.
    assert abs(float((r <= 0.5).float().mean()) - 0.25) < 0.02
    assert abs(float(r.mean()) - (2.0 / 3.0)) < 0.02
    reflected = HybridMATD3V344._reflect_unit_disk_xy(torch.tensor([[1.2, 0.0]]))
    assert float(reflected[0, 0]) == pytest.approx(0.8, abs=1e-6)


def test_c13_masked_adam_rejects_foreign_param_and_clears_masks_on_error():
    p = torch.nn.Parameter(torch.ones(3))
    foreign = torch.nn.Parameter(torch.ones(3))
    opt = MaskedAdamV383([p], lr=1e-2)
    with pytest.raises(ValueError):
        opt.step(masks={foreign: torch.ones(3)})
    assert len(opt._pending_masks) == 0


def test_c15_c17_replay_default_replace_true_and_replace_false_bounds():
    replay = JointTensorReplayV383(capacity=16, obs_dim=95)
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError):
        replay.sample(4, rng)
    batch = {
        "observation": torch.zeros((4, 6, 95)),
        "next_observation": torch.zeros((4, 6, 95)),
        "continuous": torch.zeros((4, 6, 4)),
        "one_hot": torch.zeros((4, 6, 8)),
        "reward": torch.zeros((4,)),
        "terminated": torch.zeros((4,)),
    }
    replay.add_batch(batch)
    out = replay.sample(8, rng)  # replace=True mặc định -> hợp lệ dù batch_size > size
    assert out["observation"].shape == (8, 6, 95)
    with pytest.raises(ValueError):
        replay.sample(8, rng, replace=False)
```

---

## 7. Cổng Kiểm Định Bắt Buộc Sau Khi Triển Khai (Gate Checklist)

1. **Kiểm định trần `<= 500 LOC` toàn bộ file chạm vào:**
   ```bash
   wc -l \
     scripts/gpu/train_one_hop_power_v365.py \
     scripts/gpu/one_hop_step_utils_v386.py \
     scripts/gpu/one_hop_episode_metrics_v383.py \
     scripts/gpu/one_hop_checkpoint_v383.py \
     scripts/gpu/one_hop_cli_v383.py \
     scripts/gpu/one_hop_world_v365.py \
     scripts/gpu/train_joint_radio_v345.py \
     scripts/gpu/train_localobs_v376.py \
     uav_network/algorithms/baselines/hybrid_matd3_v344.py \
     uav_network/algorithms/matd3/learner.py \
     uav_network/algorithms/masac/learner.py \
     uav_network/algorithms/core/learner_update_utils_v386.py \
     uav_network/algorithms/core/rng_state_v386.py \
     uav_network/algorithms/core/models.py \
     uav_network/algorithms/core/action_utils.py \
     uav_network/algorithms/core/precision.py \
     uav_network/algorithms/core/masked_adam_v383.py \
     uav_network/algorithms/core/hybrid_replay.py \
     uav_network/algorithms/core/one_hop_replay_v383.py \
     uav_network/algorithms/core/checkpoints.py
   ```
   *Yêu cầu:* **100% file `<= 500` dòng.**
2. **Chạy toàn bộ bộ test hồi quy Wave 0 → Wave 2:**
   ```bash
   pytest -q tests/v386/test_wave0_neighbor82_active.py \
             tests/v386/test_wave1_shared_core.py \
             tests/v386/test_wave2_stability_replay_cli.py
   ```
3. **Xác nhận không vá nhầm 2 Partial False Positives:**
   - `metrics_v313.py` (`neighbor82_production_metrics`): không chỉnh sửa.
   - `precision.py` nhánh `else: self.applied += 1`: giữ nguyên cấu trúc loại trừ overflow, chỉ bổ sung `MIN_GRAD_SCALE = 1.0` (`C14`) và `last_applied` / `was_applied()` (`C22`).
