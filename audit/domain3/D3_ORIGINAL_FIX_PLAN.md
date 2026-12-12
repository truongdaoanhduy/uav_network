# Kế Hoạch Sửa Lỗi Tối Ưu — Domain 3 (Networking PHY, RF Channel, Diffraction, SINR, Power Control & Radio Energy)

- **Codebase mục tiêu**: `/working_dir/c_1576c711e877ab7e/work_v394/UAV_NETWORK_V394_SOURCE`
- **Tài liệu đầu vào đã tổng hợp**:
  - `D3_adjudicated.md`: 21 lỗi xác nhận (**16 `CONSENSUS_CONFIRMED`**, **5 `ADJUDICATOR_CONFIRMED`**; **6 High, 12 Medium, 3 Low**, 0 Critical), 4 loại bỏ (`R3-01`–`R3-04`), 5 đánh đổi thiết kế có chủ đích (`T3-01`–`T3-05`).
  - `D3_fixA.md` & `D3_fixB.md`: 2 phương án sửa độc lập được đối chiếu, chọn lọc và hợp nhất theo hệ quy chiếu:
    1. **UavNetSim-v1** (`third_party/UavNetSim/`) là chuẩn gốc cho PHY, A2A path loss, overlap SINR, IEEE 802.11b (`abs(ch1 - ch2) < 5`) và năng lượng RF.
    2. **Xue et al. (2026)** chỉ bổ sung vùng blackout/mất tín hiệu.
    3. **NVIDIA Warp (CPU + CUDA/GPU song song)**, độ chính xác **FP32**, không đồng bộ `.numpy()` trong vòng lặp nóng, không phình ABI bộ nhớ `NetworkBuffersV67` khi không cần thiết.

---

## 1. Bảng Tổng Hợp Điều Hành (Executive Summary Table)

| Bug ID | Severity | Reachability | Fix Agreement A vs B | Target File:Line | Implementation Wave |
|---|---|---|---|---|---|
| **D3-01** | **HIGH** | Active (`route_mode == 2`, dynamic PHY / blackout / death) | **AGREE (Merged A+B)** — Cùng tích phân instantaneous gain & `-1.0` sentinel; lấy tối ưu unicast $O(1)$ + dead-`rx` sentinel của A | `gpu/kernels/source_overlap_v383.py:9-40, 147-161` | **P0** |
| **D3-02** | **HIGH** | Active (`source_dynamic_phy_v330=True`) | **AGREE (Prefer A)** — Cùng phát hiện chuyển trạng thái 0/khác-0 & `radio_alive == 0`; A trả sớm & reset `last_time = -1` an toàn hơn | `gpu/kernels/phy_motion_v330.py:56-88` | **P0** |
| **D3-03** | **HIGH** | Active (`route_mode == 2`, multichannel / listen energy) | **AGREE (Prefer A)** — Cùng bỏ `{1,6,11}` dùng `abs(ch-och)<5` và single-channel listen; A dùng chung helper trong `mac_storage_v383.py` (không lặp code) | `gpu/kernels/source_overlap_v383.py:70-130`, `mac_storage_v383.py`, `mac_v67.py:86-155` | **P0** |
| **D3-04** | **MEDIUM** | Active (`route_mode == 2`, `ack_power_control_v392 != 0`) | **HIGHEST CONFIDENCE (Identical)** — Triệt tiêu tận gốc nhờ cộng trực tiếp interferer với `ack_sidecar_w_v392` (hợp nhất với `D3-01`/`D3-03`) | `gpu/kernels/source_overlap_v383.py:94-95, 130` | **P0** |
| **D3-06** | **HIGH** | Active (mọi đường năng lượng khi đổi `pa_slope`) | **AGREE (Merged A+B)** — Cùng thêm `SimDimsV67.pa_slope` & sửa 11 vị trí `5.0e-6`; thêm params + `validate()` của B trên `GPUWorldV79Params` | `gpu/state_v67.py:112`, `runtime_v67.py:210`, `mission_v79.py:140-170`, 5 kernel files (11 sites) | **P0** |
| **D3-07** | **HIGH** | Reachable (`(E*M, 2)` per-env hoặc `(M, 3)` shared blackout) | **HIGHEST CONFIDENCE (Identical)** — Thay `bo_stride > 0` bằng `blackout_xy.shape[1] >= 3` | `gpu/kernels/phy_v67.py:60, 143-145` | **P0** |
| **D3-08** | **HIGH** | Active (`obstacle_model="rooftop_knife_edge"`) | **AGREE (Merged A+B)** — Cùng sửa 3D slant, wall-grazing, `WAVELENGTH_M`; giữ 12-arg signature của B + xử lý interior không kỳ dị | `gpu/kernels/roof_diffraction_v250.py:13, 30-90` | **P0** |
| **D3-21** | **LOW** | Active (`route_mode == 2`, radio chết giữa TX) | **HIGHEST CONFIDENCE (Identical)** — Thêm `if s.radio_alive[e, target] == wp.uint8(0): continue` (hợp nhất với `D3-01`) | `gpu/kernels/source_overlap_v383.py:15-24` | **P0** |
| **D3-05** | **MEDIUM** | Latent in V80; active via direct `WarpCompressedRadioNetworkV67` (`route_mode in (0,1)`) | **HIGHEST CONFIDENCE (Identical)** — Bổ sung `ack_tx_power_w > 0.0` và `ack_power_control_v392 != 0` | `gpu/kernels/frame_rf_v383.py:6-14` | **P1** |
| **D3-09** | **MEDIUM** | Reachable (`rooftop_knife_edge` với cylinder / hoán vị chỉ số) | **AGREE (Merged A+B)** — Endpoint sort trong NumPy + validate host (B) + fail-closed Warp guard (A) | `gpu/kernels/phy_v67.py:49-89, 195-211`, `mission_v79.py:215-225` | **P1** |
| **D3-12** | **MEDIUM** | Active (bước cạn pin ở mọi run V383+) | **AGREE (Prefer A)** — Cùng dùng `battery - comp` cho `actual`; A thêm `wp.clamp` cho `funded_fraction` và gán `battery = 0.0` | `gpu/kernels/radio_energy_v383.py:57-69` | **P1** |
| **D3-16** | **MEDIUM** | Active (`source_dynamic_phy_v330=True`) | **AGREE (Merged A+B)** — Cùng thêm `world_size_m, clamp_bounds`; lấy `wp.isfinite` + `grid_w * 50.0` của A | `gpu/kernels/phy_motion_v330.py:13-31`, `mission_v80.py:194-198` | **P1** |
| **D3-17** | **MEDIUM** | Reachable (`route_mode != 2`, `source_multichannel != 0`, direct ACK lock) | **HIGHEST CONFIDENCE (Identical)** — Đọc kênh tại `excl + 3 * dims.n_radio` khi `rx_lock_direct_ack != 0` | `gpu/kernels/mac_v67.py:46-66` | **P1** |
| **D3-18** | **MEDIUM** | Active (`route_mode == 2` + `energy_full_step_preflight`, hoặc bare V80 `radio_rx_power_w_v345`) | **DIFFER (Prefer B + A scaling)** — Cùng gom listen reserve về `mission_v80.py`; chọn cận trên chứng minh được của B kết hợp `min(radio_n - 1, SOURCE_PHY_ACK_CAP)` + `radio_power_w` sạch trong `rotary_energy.py` | `gpu/mission_v80.py:166-176`, `mobility/rotary_energy.py:45-79`, `scripts/gpu/radio_listen_world_v345.py:36-39` | **P1** |
| **D3-19** | **MEDIUM** | Active (Parts 1–2 in Mode 2); Latent (Part 3 direct `step()`) | **AGREE P1–2 / DIFFER P3 (Prefer B)** — P1 (`-1e-6` J) & P2 (`radio_alive` guard) giống hệt; P3 chọn chứng minh đại số + host guard `clear_accumulators=False` của B (không đổi kernel ABI) | `radio_energy_v383.py:54-56`, `ack_carry_energy_v392.py:15-31`, `runtime_v67.py:step()` | **P1** |
| **D3-14** | **MEDIUM** | Latent (`n_uav == 6`), breaks `n_uav != 6` | **AGREE (Prefer B)** — Cùng tham số hóa `gcs_id`/`n_radio`; B truyền `dims: SimDimsV67` cho `phy_motion_v330.py` gọn hơn | `gcs_rf_v323.py:10-20`, `phy_motion_v330.py:13-53`, `mission_v79.py:351-362`, `mission_v80.py:150-215` | **P2** |
| **D3-15** | **MEDIUM** | Active (môi trường CPU không cài `warp`) | **HIGHEST CONFIDENCE (Identical)** — Bọc `if HAS_WARP:` cho 3 file lỗi + chuyển import Warp-only vào trong `if HAS_WARP:` ở 5 file caller | `ack_rf_v383.py`, `radio_energy_v383.py`, `ack_carry_energy_v392.py` + 5 caller files | **P2** |
| **D3-10** | **MEDIUM** | Dead/legacy in production; tested in V57 | **HIGHEST CONFIDENCE (Identical)** — Nguồn `uavnetsim_borrowed_v311.SOURCE`, endpoint sort, `max(z0,z1)>=0`, bounds guard | `gpu/kernels/phy.py:21-26, 66-72, 165-189, 230-247` | **P3** |
| **D3-11** | **MEDIUM** | Active (CPU reference `SevenRadioCsmaCaNetwork`) | **AGREE (Merged A+B)** — Cùng vá `radio_alive`, latch TX power/channel, `_channel_overlaps`, và opt-in UavNetSim overlap SINR; giữ `ack_pend_channel` của B | `communication/channel.py:6-168`, `communication/common.py` | **P3** |
| **D3-13** | **LOW** | Dead code (0 active callers), still importable | **AGREE (Merged A+B)** — Vá đủ 4 kernel; dùng docstring `DEPRECATED` (B) tránh phá `pytest -W error` + zero `comp` khi clamp `e_max_j` (A) | `radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py` | **P3** |
| **D3-20** | **LOW** | Active (CPU reference `common.py` với UAV ngoài lưới) | **HIGHEST CONFIDENCE (Identical)** — Thêm bounds guard `[0, grid_w * cell_size_m)` + `math.floor` | `communication/common.py:224-227` | **P3** |

> **Thống kê đồng thuận**: **8/21** lỗi có Fix A và Fix B giống hệt nhau (**HIGHEST CONFIDENCE**), **11/21** lỗi đồng thuận hoàn toàn về hướng gốc và hợp nhất chi tiết tốt nhất của A+B, chỉ **2/21** lỗi (`D3-18`, `D3-19` Phần 3) có cách tiếp cận khác nhau rõ rệt và đã chọn phương án an toàn hơn về toán học & ABI.

---

## 2. Chi Tiết Giải Pháp Tối Ưu Cho Từng Lỗi (`D3-01` – `D3-21`)

### Nhóm Hợp Nhất P0: `D3-01`, `D3-03`, `D3-04`, `D3-21` — Tích phân RF/SINR theo gain tức thời, kênh 802.11b tổng quát, năng lượng nghe 1 kênh và bảo vệ `target` chết

- **Mức độ / Trạng thái**: `D3-01` (**HIGH**), `D3-03` (**HIGH**), `D3-04` (**MEDIUM**), `D3-21` (**LOW**) — 3 `CONSENSUS_CONFIRMED` + 1 `ADJUDICATOR_CONFIRMED` (`D3-21`).
- **Tệp mục tiêu**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:1-163`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (đặt helper dùng chung `_selected_cca_channel_v384`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:86-155` (gọi `_selected_cca_channel_v384` thay mã lặp)

#### Nguyên nhân gốc
1. **`D3-01`**: `_accumulate_rf_v383` chỉ cộng `power * dt` mà không nhân `s.gain`, trì hoãn toàn bộ phép nhân gain sang `_source_frame_sinr_v319` tại thời điểm kết thúc khung (`end_time`). Khi `phy_v67.py:178-191` đặt `s.gain[e, u, :] = 0.0` lúc radio chết hoặc vào vùng blackout Xue, toàn bộ nhiễu lịch sử của nguồn nhiễu `other` bị xóa hồi tố; ngược lại nếu TX/RX thoát blackout ngay trước `end_time`, khung vẫn giải mã thành công dù bị blackout giữa khung.
2. **`D3-03`**: `_source_overlap_energy_v384` mã hóa cứng 3 biến `p_ch1`, `p_ch6`, `p_ch11`, bỏ rơi im lặng mọi kênh 802.11b ngoài `{1, 6, 11}`, chọn sai 1 bucket khi `source_multichannel == 0`, và tính năng lượng nghe bằng `wp.max(p_ch1, p_ch6, p_ch11)` khiến 1 radio đơn bị trừ năng lượng nghe đồng thời trên cả 3 kênh trực giao.
3. **`D3-04`**: Dòng 130 trừ `ack_tx_w_v383(dims, tx_p) * gain` thay vì công suất đã chốt `ack_sidecar_w_v392(...) * gain`, làm sai lệch mảng chẩn đoán `rx_interf_energy` dưới V392 learned ACK power control (và tiềm ẩn triệt tiêu dấu phẩy động FP32 khi trừ tổng cho tín hiệu).
4. **`D3-21`**: Vòng lặp `for target in range(n):` thiếu kiểm tra `if s.radio_alive[e, target] == wp.uint8(0): continue`.

#### Bằng chứng
- `source_overlap_v383.py:40`: `s.rx_rf_exposure_v383[e,n+frame*n+other]+=power*dt`
- `source_overlap_v383.py:155-160`: `gain=1.0 if other==rx else s.gain[e,other,rx]` / `desired = desired_w * s.gain[e,tx,rx]`
- `source_overlap_v383.py:107-110`: `busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0 else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))`
- `source_overlap_v383.py:94, 130`: `ack_sidecar_w_v392(...)` vs `ack_tx_w_v383(...)`
- `source_overlap_v383.py:15-24`: thiếu `radio_alive[e, target]` guard.

#### Đối chiếu Fix A vs Fix B
- **Điểm đồng thuận (HIGHEST CONFIDENCE)**: Cả hai đều tái sử dụng **không tốn thêm VRAM/ABI** bộ đệm `s.rx_rf_exposure_v383[e, n + frame*n + rx]` để tích phân năng lượng tín hiệu mong muốn tức thời $\int P_{\text{tx}} G_{\text{tx,rx}}(t)\,dt$ (gán sentinel `-1.0` khi xảy ra blackout/outage giữa khung) và tích phân trực tiếp nhiễu đồng kênh vào `s.rx_interf_energy[e, n + frame*n + rx]`. Khi gain tĩnh, công thức tương đương đại số tuyệt đối với `third_party/UavNetSim/phy/channel.py:155-197`. Cả hai đều bỏ 3 bucket `{1,6,11}`, dùng điều kiện chồng kênh `abs(ch - och) < 5`, và chỉ tính năng lượng nghe trên 1 kênh duy nhất mà radio đang nghe.
- **Điểm khác biệt & Quyết định hợp nhất**:
  1. **Xử lý `rx` chết giữa khung**: Fix A gán `s.rx_rf_exposure_v383[e, idx] = float(-1.0)` khi `radio_alive[e, rx] == 0`; Fix B chỉ `continue` (dễ sót giá trị dương cũ nếu `rx` chết sau nửa khung). **Chọn Fix A**.
  2. **Hiệu năng vòng lặp GPU/CUDA**: Fix A tách nhánh unicast/ACK ($O(1)$ đúng 1 `rx`) và chỉ lặp `for rx in range(n)` cho broadcast (`nh < 0`); Fix B lặp đủ `range(n)` cho mọi khung. **Chọn Fix A**.
  3. **Kiến trúc DRY**: Fix A đưa `_selected_cca_channel_v384` vào `mac_storage_v383.py` để cả `mac_v67.py:_busy_v67` và `source_overlap_v383.py` dùng chung 1 nguồn chuẩn và tái sử dụng `_channel_overlaps_v323`. Fix B nhân bản logic trong `source_overlap_v383.py`. **Chọn Fix A**, kết hợp ép kiểu `float(-1.0)` / `float(0.0)` tường minh của Fix B để an toàn FP32 trên Warp CUDA.

#### Giải pháp tối ưu đề xuất (Exact Code)

1. **Thêm vào `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py`** (trong khối `if HAS_WARP:`):
```python
    @wp.func
    def _selected_cca_channel_v384(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int,
    ) -> int:
        """Single channel a half-duplex radio is tuned to for CCA / RX listening."""
        wanted = int(SOURCE_CH_0)
        if dims.source_multichannel == 0:
            return wanted
        if (dims.route_mode == 2 and int(s.retries[e, r]) == 0 and
                (s.hello_pending[e, r] != wp.uint8(0) or int(s.q_count[e, r]) > 0)):
            selected = int(-1)
            for p in range(int(s.q_count[e, r])):
                phys = int(s.q_order[e, r, p])
                if s.q_used[e, r, phys] == wp.uint8(0):
                    continue
                if s.q_expiry[e, r, phys + dims.q_cap] != 0 or s.q_expiry[e, r, phys] <= s.now[e]:
                    continue
                dst = int(s.q_dst[e, r, phys])
                if dst < 0 or dst >= dims.n_radio:
                    continue
                if int(s.route_hop[e, r, dst]) < 0 or s.route_expiry[e, r, dst] <= s.now[e]:
                    continue
                if int(s.q_type[e, r, phys]) == PKT_E2E_ACK:
                    selected = phys
                    break
                if selected < 0:
                    selected = phys
            if s.hello_pending[e, r] != wp.uint8(0):
                head = int(s.dsdv_ctrl_head[e, r])
                ctrl_ch = int(s.dsdv_ctrl_ids[e, r, head + DSDV_CTRL_CAP])
                if selected >= 0 and s.dsdv_ctrl_arrival[e, r, head] >= s.q_arrival[e, r, selected]:
                    wanted = int(s.q_expiry[e, r, selected + 2 * dims.q_cap])
                else:
                    wanted = ctrl_ch
            elif selected >= 0:
                wanted = int(s.q_expiry[e, r, selected + 2 * dims.q_cap])
        elif s.hello_pending[e, r] != wp.uint8(0) and int(s.retries[e, r]) == 0:
            wanted = int(s.dsdv_ctrl_ids[e, r, int(s.dsdv_ctrl_head[e, r]) + DSDV_CTRL_CAP])
        elif int(s.active_slot[e, r]) >= 0:
            wanted = int(s.q_expiry[e, r, int(s.active_slot[e, r]) + 2 * dims.q_cap])
        elif int(s.q_count[e, r]) > 0:
            wanted = int(s.q_expiry[e, r, int(s.q_order[e, r, 0]) + 2 * dims.q_cap])
        return wanted
```
Trong `mac_v67.py:_busy_v67`, thay khối tính `wanted` (dòng 92–141) bằng `wanted = _selected_cca_channel_v384(s, dims, e, r)`.

2. **Thay thế `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py`**:
```python
"""Overlap received-signal/interference energy matching pinned UavNetSim + Xue blackouts."""
from zhang_xue.gpu.state_v67 import (
    HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
    SOURCE_PHY_ACK_CAP, NEVER_US, ST_TX, ST_TX_ACK, UAVNETSIM_CCA_W,
)

if HAS_WARP:
    from .frame_rf_v383 import _v337_main_tx_w
    from .ack_rf_v383 import ack_sidecar_w_v392
    from .mac_storage_v383 import _channel_overlaps_v323, _selected_cca_channel_v384

    @wp.func
    def _accumulate_frame_rx_v394(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int,
        target: int, kind: int, ch: int, desired_w: float,
        rx: int, frame: int, frame_dt: float, tx_p: float, ack_cap: int,
    ):
        n = dims.n_radio
        idx = n + frame * n + rx
        if s.radio_alive[e, rx] == wp.uint8(0):
            s.rx_rf_exposure_v383[e, idx] = float(-1.0)
            return
        g_sig = s.gain[e, target, rx]
        if g_sig <= 0.0:
            # Mid-frame blackout / opaque loss: frame cannot survive outage.
            s.rx_rf_exposure_v383[e, idx] = float(-1.0)
        elif s.rx_rf_exposure_v383[e, idx] >= 0.0:
            s.rx_rf_exposure_v383[e, idx] += desired_w * g_sig * frame_dt
        interf_w = float(0.0)
        for other in range(n):
            if s.radio_alive[e, other] == wp.uint8(0):
                continue
            g_int = float(1.0) if other == rx else s.gain[e, other, rx]
            if g_int <= 0.0:
                continue
            st = int(s.state[e, other])
            if (st == ST_TX or st == ST_TX_ACK) and not (other == target and kind == 0):
                och = int(s.dsdv_purge_due[e, other + 2 * n])
                if _channel_overlaps_v323(dims.source_multichannel, ch, och) != 0:
                    interf_w += _v337_main_tx_w(s, dims, e, other, tx_p) * g_int
            for k2 in range(ack_cap):
                if s.direct_ack_end[e, other + k2 * n] != NEVER_US and not (other == target and kind == 1 + k2):
                    och_k = int(s.dsdv_purge_due[e, other + (3 if k2 == 0 else 4 + k2) * n])
                    if _channel_overlaps_v323(dims.source_multichannel, ch, och_k) != 0:
                        interf_w += ack_sidecar_w_v392(s, dims, e, other, k2, tx_p) * g_int
        s.rx_interf_energy[e, idx] += interf_w * frame_dt

    @wp.func
    def _source_overlap_energy_v384(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, until_us: int, tx_p: float, cca_th: float,
    ):
        """Integrate instantaneous gain-weighted desired signal, interference,
        TX-union airtime, and single-channel CCA-busy RX listen time over [prior, until_us).
        """
        prior = s.rx_interf_last_us[e, 0]
        dt = until_us - prior
        if dt <= 0:
            return
        frame_dt = float(dt)
        n = dims.n_radio
        ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1

        # 1. Per-frame desired signal energy (rx_rf_exposure_v383) and
        #    co-channel interference energy (rx_interf_energy), with instantaneous gains.
        for target in range(n):
            if s.radio_alive[e, target] == wp.uint8(0):
                continue
            st_t = int(s.state[e, target])
            if st_t == ST_TX or st_t == ST_TX_ACK:
                nh = int(s.next_hop[e, target])
                ch = int(s.dsdv_purge_due[e, target + 2 * n])
                desired_w = _v337_main_tx_w(s, dims, e, target, tx_p)
                frame = 2 * target
                if nh >= 0:
                    if nh != target and nh < n:
                        _accumulate_frame_rx_v394(s, dims, e, target, 0, ch, desired_w, nh, frame, frame_dt, tx_p, ack_cap)
                else:
                    for rx in range(n):
                        if rx != target:
                            _accumulate_frame_rx_v394(s, dims, e, target, 0, ch, desired_w, rx, frame, frame_dt, tx_p, ack_cap)
            for k in range(ack_cap):
                ack_idx = target + k * n
                if s.direct_ack_end[e, ack_idx] == NEVER_US:
                    continue
                rx = int(s.direct_ack_dst[e, ack_idx])
                if rx < 0 or rx >= n or rx == target:
                    continue
                ch = int(s.dsdv_purge_due[e, target + (3 if k == 0 else 4 + k) * n])
                desired_w = ack_sidecar_w_v392(s, dims, e, target, k, tx_p)
                frame = (2 * target + 1) if k == 0 else (2 * n + (k - 1) * n + target)
                _accumulate_frame_rx_v394(s, dims, e, target, 1 + k, ch, desired_w, rx, frame, frame_dt, tx_p, ack_cap)

        # 2. Per-radio TX-union airtime and single-channel CCA-busy RX listen time.
        for rx in range(n):
            if s.radio_alive[e, rx] == wp.uint8(0):
                continue
            rx_txing = int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK
            if not rx_txing:
                for k in range(ack_cap):
                    if s.direct_ack_end[e, rx + k * n] != NEVER_US:
                        rx_txing = True
                        break
            if rx_txing:
                s.tx_union_airtime_us_v388[e, rx] += dt
            elif dims.radio_listen_energy != 0:
                listen_ch = _selected_cca_channel_v384(s, dims, e, rx)
                busy_rf_w = float(0.0)
                for other in range(n):
                    if other == rx or s.radio_alive[e, other] == wp.uint8(0):
                        continue
                    g = s.gain[e, other, rx]
                    if g <= 0.0:
                        continue
                    st_o = int(s.state[e, other])
                    if st_o == ST_TX or st_o == ST_TX_ACK:
                        och = int(s.dsdv_purge_due[e, other + 2 * n])
                        if _channel_overlaps_v323(dims.source_multichannel, listen_ch, och) != 0:
                            busy_rf_w += _v337_main_tx_w(s, dims, e, other, tx_p) * g
                    for k in range(ack_cap):
                        if s.direct_ack_end[e, other + k * n] != NEVER_US:
                            och_k = int(s.dsdv_purge_due[e, other + (3 if k == 0 else 4 + k) * n])
                            if _channel_overlaps_v323(dims.source_multichannel, listen_ch, och_k) != 0:
                                busy_rf_w += ack_sidecar_w_v392(s, dims, e, other, k, tx_p) * g
                if busy_rf_w >= cca_th:
                    s.rx_decoded_airtime_us[e, rx] += dt
        s.rx_interf_last_us[e, 0] = until_us

    @wp.func
    def _source_overlap_energy_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, until_us: int, tx_p: float,
    ):
        _source_overlap_energy_v384(s, dims, e, until_us, tx_p, float(UAVNETSIM_CCA_W))

    @wp.func
    def _source_frame_sinr_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int,
        tx: int, rx: int, kind: int, duration: int, noise_w: float,
    ) -> float:
        n = dims.n_radio
        frame = 2 * tx + kind if kind <= 1 else 2 * n + (kind - 2) * n + tx
        idx = n + frame * n + rx
        sig_energy = s.rx_rf_exposure_v383[e, idx]
        if sig_energy <= 0.0:
            return float(0.0)
        dur_f = float(wp.max(1, duration))
        desired = sig_energy / dur_f
        effective_interference = s.rx_interf_energy[e, idx] / dur_f
        return desired / (noise_w + effective_interference)
```

#### Kiểm thử xác minh
1. **Dead interferer (`D3-01`)**: Phát victim `[0, 1000 us]` và interferer mạnh `[0, 500 us]`, tại `500 us` đặt `radio_alive[other] = 0` và `gain[other, :] = 0`. Xác nhận `_source_frame_sinr_v319` vẫn giữ 50% nhiễu tích lũy trên cả CPU và CUDA.
2. **Mid-frame blackout (`D3-01`)**: Khởi chạy khung khi `gain[tx, rx] = 0` nửa đầu, bật lại `gain > 0` nửa sau; xác nhận `_source_frame_sinr_v319 == 0.0`.
3. **Kênh 802.11b tổng quát (`D3-03`)**: Kiểm tra cặp kênh `(3, 7)` gây nhiễu (`|3-7| = 4 < 5`), cặp `(3, 8)` không gây nhiễu (`|3-8| = 5`).
4. **Nghe đơn kênh (`D3-03`)**: `source_multichannel=True, radio_listen_energy=True`, RX nhàn rỗi ở kênh 1 trong khi TX phát mạnh trên kênh 6 & 11; xác nhận `rx_decoded_airtime_us[rx] == 0`.
5. **V392 ACK diagnostic (`D3-04`)**: `ack_power_control_v392=1`, `direct_ack_power_v392 = 0.5 W != ack_tx_w_v383 = 0.1 W`, không có nhiễu ngoài; xác nhận `rx_interf_energy == 0.0`.
6. **Dead target (`D3-21`)**: Đặt `radio_alive[target] = 0` giữa TX; xác nhận không tích lũy thêm năng lượng trên slot của `target`.

---

### `D3-02` — `apply_source_snapshot_policy_v330` lưu gain cũ khác 0 tới 100 ms khi vượt biên blackout hoặc chết radio

- **Mức độ / Trạng thái**: **HIGH** / `CONSENSUS_CONFIRMED` — **Wave P0**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:56-88`

#### Nguyên nhân gốc
`apply_source_snapshot_policy_v330` chỉ làm mới `state.gain[e, tx, rx]` khi `t - last >= 100_000` µs, đổi episode, hoặc dịch chuyển đầu cuối `>= 1.0` m; hoàn toàn bỏ qua bước nhảy rời rạc `0 <-> >0` khi UAV bay chậm qua biên blackout Xue hoặc khi `radio_alive` tụt về `0`.

#### Bằng chứng
- `phy_motion_v330.py:71, 81-83`: `stale = last<0 or ... or t-last>=100_000`, `stale = dtx>=1.0 or drx>=1.0`.

#### Đối chiếu Fix A vs Fix B
- Cả hai đều bổ sung điều kiện làm mới tức thì khi `(cur_g <= 0.0) != (comp_g <= 0.0)` hoặc `radio_alive == 0`.
- **Chọn Fix A**: Fix A có nhánh trả sớm khi `radio_alive == 0`, chủ động đặt `state.gain[e, tx, rx] = 0.0` và `last_time[e, tx, rx] = -1` (không phụ thuộc vào việc `computed` đã được xóa về 0 hay chưa và đảm bảo khởi tạo sạch nếu reset/hồi sinh).

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py
@@ -66,11 +66,22 @@ if HAS_WARP:
         e,tx,rx=wp.tid()
         if tx==rx or blocked[e]!=wp.uint8(0):
             return
+        if state.radio_alive[e, tx] == wp.uint8(0) or state.radio_alive[e, rx] == wp.uint8(0):
+            state.gain[e, tx, rx] = 0.0
+            last_time[e, tx, rx] = -1
+            return
         t=state.now[e]
         last=last_time[e,tx,rx]
-        stale=last<0 or last_episode[e,tx,rx]!=state.episode[e] or t<last or t-last>=100_000
+        comp_g=computed[e,tx,rx]
+        cur_g=state.gain[e,tx,rx]
+        # Discrete visibility/blackout/opacity state flips must take effect
+        # immediately rather than waiting up to 100ms or 1m displacement.
+        state_flip=(comp_g<=0.0)!=(cur_g<=0.0)
+        stale=(last<0 or last_episode[e,tx,rx]!=state.episode[e]
+               or t<last or t-last>=100_000 or state_flip)
         if not stale:
             dtx=wp.float32(0)
             drx=wp.float32(0)
@@ -80,7 +91,7 @@ if HAS_WARP:
             # Source Sionna A2A _is_stale uses >=1m at each endpoint.
             stale=dtx>=1.0 or drx>=1.0
         if stale:
-            state.gain[e,tx,rx]=computed[e,tx,rx]
+            state.gain[e,tx,rx]=comp_g
             last_time[e,tx,rx]=t
             last_episode[e,tx,rx]=state.episode[e]
             for k in range(3):
```

#### Kiểm thử xác minh
1. Cho UAV bay `2 m/s` (`0.02 m` mỗi lát 10 ms) qua ranh giới blackout Xue; xác nhận `state.gain` về `0.0` ngay đúng lát vào blackout và hồi lại `> 0.0` ngay đúng lát ra blackout.
2. Làm mới gain ở `slice_index = 99`, tắt `radio_alive[0, 0] = 0` trước bước `k+1`; xác nhận `state.gain[0, 0, :] == 0.0` và `state.gain[0, :, 0] == 0.0` ngay ở lát `0`.

---

### `D3-06` — Mã hóa cứng hệ số dốc PA `5.0e-6` ($\eta = 0.20$) tại 11 vị trí kernel đang hoạt động

- **Mức độ / Trạng thái**: **HIGH** / `CONSENSUS_CONFIRMED` — **Wave P0**
- **Tệp mục tiêu**:
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py:112-115`
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:210-213`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:140-170`
  - `radio_energy_v383.py:40`, `ack_carry_energy_v392.py:23,31`, `events_v67.py:157,161,430,434`, `event_finish_v383.py:90,94,104`, `event_queue_v383.py:337`

#### Nguyên nhân gốc
11 biểu thức tính chênh lệch năng lượng PA đều viết cứng `5.0e-6` (`1 / 0.20 * 1e-6`), tách rời khỏi `pa_dc_w`. Nếu cấu hình mô hình UavNetSim thuần RF (`pa_static_w = 0.0, pa_slope = 1.0`) hoặc PA khác hiệu suất, bảo toàn năng lượng bị phá vỡ và có thể sinh `joules < 0` làm bật cờ lỗi dính `net.overflow[e] = 1`.

#### Bằng chứng
- Quét toàn kho xác nhận 11 vị trí active + 1 vị trí legacy (`ack_power_v373.py:34`) đều ghi cứng `5.0e-6`/`5.e-6`.

#### Đối chiếu Fix A vs Fix B
- **Đồng thuận hoàn toàn (Merged A+B)**: Cả hai đều thêm `pa_slope: wp.float32` (mặc định `5.0`) vào `SimDimsV67` và thay cả 11 vị trí bằng `(dims.pa_slope * 1.0e-6)`. Fix B bổ sung khai báo `pa_static_w: float = 0.5`, `pa_slope: float = 5.0` và kiểm tra hợp lệ (`math.isfinite` & `>= 0.0`) ngay trên `GPUWorldV79Params`. **Hợp nhất đầy đủ cả hai**.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/state_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/state_v67.py
@@ -111,6 +111,7 @@ if HAS_WARP:
         radio_listen_energy: wp.int32
         ack_tx_power_w: wp.float32
         ack_power_control_v392: wp.int32
+        pa_slope: wp.float32  # DC W per RF W (default 5.0 => eta=0.20; UavNetSim RF-only => 1.0)
         node_mask_all: wp.uint32
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py
@@ -209,6 +209,7 @@ class WarpCompressedRadioNetworkV67:
         self.dims.ack_tx_power_w = 0.0
         self.dims.ack_power_control_v392 = 0
+        self.dims.pa_slope = 5.0
```
Trong `mission_v79.py`: thêm `pa_static_w: float = 0.5`, `pa_slope: float = 5.0` trên `GPUWorldV79Params`, kiểm tra `math.isfinite(...) and >= 0.0` trong `validate()`, tính `self.pa_dc_w = self.pa_static_w + self.pa_slope * params.tx_power_w`, và đồng bộ `self.network.dims.pa_slope = float(self.pa_slope)`.
Thay toàn bộ 11 hằng `5.0e-6` / `5.e-6` bằng `(dims.pa_slope * 1.0e-6)` tại:
- `radio_energy_v383.py:40`
- `ack_carry_energy_v392.py:23, 31`
- `events_v67.py:157, 161, 430, 434`
- `event_finish_v383.py:90, 94, 104`
- `event_queue_v383.py:337`

#### Kiểm thử xác minh
1. Cấu hình UavNetSim RF-only (`pa_static_w=0.0, pa_slope=1.0, tx_power_w=0.1`) với HELLO `0.025 W`, DATA `0.5 W`, ACK `0.2 W` xuyên biên cửa sổ; xác nhận `actual_j == 0.025*t_h + 0.5*t_d + 0.2*t_a` sai số `< 1e-6 J`, `overflow == 0` trên CPU & CUDA.
2. Cấu hình mặc định (`0.5, 5.0`) phải khớp bit với V394.

---

### `D3-07` — `_in_blackout_v67` kiểm tra `if bo_stride > 0:` thay vì số cột, gây đọc tràn bộ nhớ CUDA (OOB)

- **Mức độ / Trạng thái**: **HIGH** / `CONSENSUS_CONFIRMED` — **Wave P0**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:60, 143-145`

#### Nguyên nhân gốc
Bản NumPy kiểm tra `bo_arr.shape[1] == 3`, còn bản Warp lại dùng `if bo_stride > 0:` để đoán có cột thứ 3. Truyền mảng per-env 2 cột `(E*M, 2)` gây đọc tràn bộ nhớ `blackout_xy[:, 2]` trên CUDA; truyền mảng dùng chung 3 cột `(M, 3)` (`bo_stride == 0`) lại bỏ qua bán kính riêng ở cột 2.

#### Bằng chứng
- `phy_v67.py:60` vs `phy_v67.py:143-145`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Cả hai đều thay bằng `blackout_xy.shape[1] >= 3` trong Warp (metadata chuẩn của `wp.array2d`, không đổi chữ ký kernel) và `bo_arr.ndim == 2 and bo_arr.shape[1] >= 3` trong NumPy.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -57,7 +57,7 @@ def compute_channel_gain_v67_np(
         cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
         cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
         for m in range(len(bo_arr)):
-            radius = int(bo_arr[m, 2]) if bo_arr.shape[1] == 3 else int(blackout_r)
+            radius = int(bo_arr[m, 2]) if (bo_arr.ndim == 2 and bo_arr.shape[1] >= 3) else int(blackout_r)
             if blackout_shape in ("circle", "circle_m"):
@@ -140,9 +140,8 @@ if HAS_WARP:
         cx = wp.clamp(int(wp.floor(x / cell_size_m)), 0, grid_w - 1)
         cy = wp.clamp(int(wp.floor(y / cell_size_m)), 0, grid_w - 1)
         for m in range(n_bo):
-            radius = blackout_r
-            if bo_stride > 0:
-                radius = blackout_xy[bo_off + m, 2]
+            radius = blackout_xy[bo_off + m, 2] if blackout_xy.shape[1] >= 3 else blackout_r
             if blackout_shape_id == 1 or blackout_shape_id == 2:
```

#### Kiểm thử xác minh
1. Gọi `compute_channel_gain_v67` trên CPU & CUDA với `(E*2, 2)`, `bo_stride=2, blackout_r=3`: không crash OOB và khớp bit với `compute_channel_gain_v67_np`.
2. Gọi với `(2, 3)` (`col2 = [1, 4]`), `bo_stride=0, blackout_r=0`: Warp tôn trọng bán kính `[1, 4]` giống hệt NumPy.

---

### `D3-08` — `roof_diffraction_v250.py` dùng chiếu ngang 2D (phóng đại $v$ trên link dốc 3D), trả `0.0 dB` trong mặt bằng tòa nhà và cứng bước sóng

- **Mức độ / Trạng thái**: **HIGH** / `CONSENSUS_CONFIRMED` — **Wave P0**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:13, 30-90`

#### Nguyên nhân gốc
1. Dùng khoảng cách ngang `dist = hypot(dx, dy)` và chiều cao đứng `h = roof - z - t*dz` thay vì khoảng cách xiên 3D $L$ và độ cao vuông góc $h_\perp = h \cos\theta = h \cdot (d_{\text{horiz}}/L)$, phóng đại tham số Fresnel $v$ theo $\sec^{3/2}\theta$ (tăng ~4.5 dB giả ở góc $45^\circ$).
2. Chỉ xét `0.0 < t < 1.0`, nên khi cả hai đầu nằm trong cùng mặt bằng tòa nhà (`t0 <= 0` và `t1 >= 1`) hàm trả `0.0 dB` kể cả khi `z < roof`.
3. Điều kiện `<=` / `>=` khi `abs(d) < 1e-6` loại bỏ tia sượt đúng mép tường.
4. Ghi cứng `WAVELENGTH_M` thay vì lấy từ `uavnetsim_borrowed_v311.SOURCE`.

#### Bằng chứng
- `roof_diffraction_v250.py:13, 30, 36, 45-48, 55, 73, 81`.

#### Đối chiếu Fix A vs Fix B
- **Đồng thuận**: Cả hai đều sửa hình học 3D slant, tia sượt tường `<`/`>`, trường hợp tia thẳng đứng (`horiz <= 1e-6`), và lấy `WAVELENGTH_M` từ `uavnetsim_borrowed_v311.SOURCE`.
- **Khác biệt & Hợp nhất tối ưu**:
  1. **Chữ ký hàm Warp**: Fix B giữ nguyên 12 tham số của `_roof_loss_rect_v250` (tính `slant = wp.sqrt(d*d + dz*dz)` bên trong), không phải sửa `phy_v67.py:210`. **Chọn Fix B**.
  2. **Trường hợp cả hai đầu nằm trong mặt bằng (`t0 <= 0.0 and t1 >= 1.0`)**: Fix B chỉ xét `t = 0.5` (có thể trả `0.0 dB` nếu 1 đầu dưới mái và 1 đầu trên mái sao cho trung điểm trên mái); Fix A xét `max(eval(0.0), eval(0.5), eval(1.0))` nhưng `t = 0.0` ép `d1 = 0.01` tạo đỉnh kỳ dị nhân tạo. **Hợp nhất trơn & không kỳ dị**: nếu `min(z, z + dz) < roof and max(z, z + dz) >= 0.0`, dùng độ xuyên sâu `h_pen = roof - min(z, z + dz)` với `d_half = max(0.01, 0.5 * slant)` (đối xứng, không kỳ dị, nhất quán với nhánh tia thẳng đứng và không bỏ sót trường hợp 1 đầu dưới mái / 1 đầu trên mái).

#### Giải pháp tối ưu đề xuất (Exact Code)
```python
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE as _US
from zhang_xue.environment.rect_geometry_v234 import rectangle_height_m
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

WAVELENGTH_M: float = float(_US["light_speed_m_s"]) / float(_US["frequency_hz"])


def _roof_edge_3d_db(t: float, horiz: float, slant: float, z: float, dz: float, roof: float) -> float:
    if t <= 0.0 or t >= 1.0 or slant <= 1e-6:
        return 0.0
    d1 = max(0.01, slant * t)
    d2 = max(0.01, slant * (1.0 - t))
    h_perp = (roof - z - t * dz) * (horiz / slant)
    v = h_perp * math.sqrt(2.0 * (d1 + d2) / (WAVELENGTH_M * d1 * d2))
    return knife_edge_db(v)


def _interior_footprint_db(z: float, dz: float, slant: float, roof: float) -> float:
    z_lo = min(z, z + dz)
    z_hi = max(z, z + dz)
    if z_lo >= roof or z_hi < 0.0:
        return 0.0
    d_half = max(0.01, 0.5 * slant)
    v = (roof - z_lo) * math.sqrt(4.0 / (WAVELENGTH_M * d_half))
    return knife_edge_db(v)


def roof_loss_rect_db(p0, p1, building) -> float:
    bx, by, hx, neg_hy = map(float, building[:4])
    if neg_hy >= 0:
        raise ValueError("rooftop model requires rectangular buildings")
    hy = -neg_hy
    roof = rectangle_height_m(building)
    x, y, z = map(float, p0)
    dx, dy, dz = (float(p1[i]) - q for i, q in enumerate((x, y, z)))
    horiz = math.hypot(dx, dy)
    slant = math.sqrt(horiz * horiz + dz * dz)
    if slant <= 1e-6:
        return 0.0
    if horiz <= 1e-6:
        if x < bx - hx or x > bx + hx or y < by - hy or y > by + hy:
            return 0.0
        return _interior_footprint_db(z, dz, slant, roof)
    t0, t1 = -math.inf, math.inf
    for p, d, c, h in ((x, dx, bx, hx), (y, dy, by, hy)):
        if abs(d) < 1e-6:
            if p < c - h or p > c + h:
                return 0.0
        else:
            a, b = sorted(((c - h - p) / d, (c + h - p) / d))
            t0, t1 = max(t0, a), min(t1, b)
    if min(1.0, t1) - max(0.0, t0) <= 1e-6:
        return 0.0
    if t0 <= 0.0 and t1 >= 1.0:
        return _interior_footprint_db(z, dz, slant, roof)
    return max(
        _roof_edge_3d_db(t0, horiz, slant, z, dz, roof),
        _roof_edge_3d_db(t1, horiz, slant, z, dz, roof),
    )


if HAS_WARP:
    @wp.func
    def _knife_edge_wp_v394(v: float) -> float:
        if v <= -0.78:
            return 0.0
        xv = v - 0.1
        return wp.max(0.0, 6.9 + 20.0 * wp.log10(wp.sqrt(xv * xv + 1.0) + xv))

    @wp.func
    def _roof_edge_v250(t: float, horiz: float, slant: float, z: float, dz: float, roof: float) -> float:
        if t <= 0.0 or t >= 1.0 or slant <= 1.0e-6:
            return 0.0
        d1 = wp.max(0.01, slant * t)
        d2 = wp.max(0.01, slant * (1.0 - t))
        h_perp = (roof - z - t * dz) * (horiz / slant)
        v = h_perp * wp.sqrt(2.0 * (d1 + d2) / (float(WAVELENGTH_M) * d1 * d2))
        return _knife_edge_wp_v394(v)

    @wp.func
    def _roof_loss_rect_v250(
        x: float, y: float, z: float, dx: float, dy: float, dz: float,
        d: float, bx: float, by: float, hx: float, hy: float, roof: float,
    ) -> float:
        slant = wp.sqrt(d * d + dz * dz)
        if slant <= 1.0e-6:
            return 0.0
        if d <= 1.0e-6:
            if x < bx - hx or x > bx + hx or y < by - hy or y > by + hy:
                return 0.0
            z_lo = wp.min(z, z + dz)
            if z_lo >= roof or wp.max(z, z + dz) < 0.0:
                return 0.0
            d_half = wp.max(0.01, 0.5 * slant)
            return _knife_edge_wp_v394((roof - z_lo) * wp.sqrt(4.0 / (float(WAVELENGTH_M) * d_half)))
        t0 = float(-1.0e20)
        t1 = float(1.0e20)
        if wp.abs(dx) < 1.0e-6:
            if x < bx - hx or x > bx + hx:
                return 0.0
        else:
            a = (bx - hx - x) / dx
            b = (bx + hx - x) / dx
            t0 = wp.max(t0, wp.min(a, b))
            t1 = wp.min(t1, wp.max(a, b))
        if wp.abs(dy) < 1.0e-6:
            if y < by - hy or y > by + hy:
                return 0.0
        else:
            a = (by - hy - y) / dy
            b = (by + hy - y) / dy
            t0 = wp.max(t0, wp.min(a, b))
            t1 = wp.min(t1, wp.max(a, b))
        if wp.min(1.0, t1) - wp.max(0.0, t0) <= 1.0e-6:
            return 0.0
        if t0 <= 0.0 and t1 >= 1.0:
            z_lo = wp.min(z, z + dz)
            if z_lo >= roof or wp.max(z, z + dz) < 0.0:
                return 0.0
            d_half = wp.max(0.01, 0.5 * slant)
            return _knife_edge_wp_v394((roof - z_lo) * wp.sqrt(4.0 / (float(WAVELENGTH_M) * d_half)))
        return wp.max(
            _roof_edge_v250(t0, d, slant, z, dz, roof),
            _roof_edge_v250(t1, d, slant, z, dz, roof),
        )
```

#### Kiểm thử xác minh
1. Link $45^\circ$ `(0,0,0) -> (100,0,100)` qua mép `x=50, roof=55`: khớp công thức giải tích ITU-R P.526-16 trong `1e-4 dB` giữa NumPy và Warp CPU/CUDA.
2. Cả hai đầu trong mặt bằng tòa nhà: `z=50 < roof=75` cho suy hao `> 10 dB`; 1 đầu `z=50`, 1 đầu `z=120` vẫn cho suy hao `> 10 dB`; cả hai đầu `z=90 > 75` trả `0.0 dB`.
3. Tia sượt tường `x == bx - hx, dx == 0`: được tính nhiễu xạ giống nhau trên NumPy và Warp.

---

### `D3-05` — `_v337_main_tx_w` bỏ qua công suất ACK đã chốt trong `route_mode in (0, 1)`

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/frame_rf_v383.py:6-14`

#### Nguyên nhân gốc
`_start_v67` (`mac_v67.py:227-239`) luôn chốt `active_power` (kể cả ACK) vào `s.frame_tx_power[e, tx]`, nhưng `_v337_main_tx_w` thiếu điều kiện `dims.ack_tx_power_w > 0.0` và `dims.ack_power_control_v392 != 0`.

#### Bằng chứng
- `frame_rf_v383.py:12-14` vs `mac_v67.py:228-239, 249`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Hai bản vá giống nhau từng ký tự.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/frame_rf_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/frame_rf_v383.py
@@ -10,6 +10,9 @@ if HAS_WARP:
         return (s.frame_tx_power[e, tx]
-                if (dims.route_mode == 2 or dims.hello_power_control != 0
-                    or dims.data_power_control != 0) else base_w)
+                if (dims.route_mode == 2
+                    or dims.hello_power_control != 0
+                    or dims.data_power_control != 0
+                    or dims.ack_tx_power_w > 0.0
+                    or dims.ack_power_control_v392 != 0) else base_w)
```

#### Kiểm thử xác minh
- Khởi tạo `WarpCompressedRadioNetworkV67(..., routing_profile="legacy")`, đặt `dims.ack_tx_power_w = 0.5`, `tx_power_w = 0.1`, phát MAC ACK; xác nhận `_busy_v67`, `_sum_interf_v67`, `_refresh_interf_v307` đều thấy `0.5 W`.

---

### `D3-09` — Lệch parity CPU/Warp trên `rooftop_knife_edge` với tòa nhà trụ và thiếu sắp xếp đầu mút vật lý trong NumPy

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:49-116, 208-211`, `mission_v79.py:215-225`

#### Nguyên nhân gốc
1. NumPy báo `ValueError` khi gặp hình trụ (`bh >= 0`) trong `rooftop_knife_edge`, còn Warp dòng 208–211 lại im lặng bỏ qua (`0.0 dB`).
2. NumPy không sắp xếp 2 đầu mút `(p[e, i], p[e, j])` theo tọa độ vật lý `(x, y, z)` như Warp dòng 195–199, gây lệch FP32 trên tia sượt khi hoán vị chỉ số node.

#### Bằng chứng
- `phy_v67.py:77-89` vs `phy_v67.py:195-211`.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Merged A+B)**: Cả hai thêm kiểm tra sớm `ValueError` ở đầu `compute_channel_gain_v67_np` và sắp xếp đầu mút vật lý trong NumPy. Fix B bổ sung kiểm tra host ở `mission_v79.py`; Fix A bổ sung nhánh fail-closed trong Warp (`roof_db = wp.max(roof_db, 1.0e6)`) nếu kernel bị gọi trực tiếp với trụ. **Hợp nhất cả hai** để khóa chặt từ host đến device.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -47,6 +47,8 @@ def compute_channel_gain_v67_np(
     e_n, r_n, _ = p.shape
     gain = np.zeros((e_n, r_n, r_n), dtype=np.float32)
     b_arr = np.asarray(buildings, dtype=np.float32)
+    if obstacle_model == "rooftop_knife_edge" and len(b_arr) > 0 and np.any(b_arr[:, 3] >= 0.0):
+        raise ValueError("rooftop model requires rectangular buildings")
     bo_arr = np.asarray(blackout_centers, dtype=np.int32)
@@ -80,12 +82,19 @@ def compute_channel_gain_v67_np(
                 if _in_bo(float(p[e, j, 0]), float(p[e, j, 1])):
                     continue
-                dx = float(p[e, j, 0]) - float(p[e, i, 0])
-                dy = float(p[e, j, 1]) - float(p[e, i, 1])
-                dz = float(p[e, j, 2]) - float(p[e, i, 2])
+                xi, yi, zi = float(p[e, i, 0]), float(p[e, i, 1]), float(p[e, i, 2])
+                xj, yj, zj = float(p[e, j, 0]), float(p[e, j, 1]), float(p[e, j, 2])
+                if xi > xj or (xi == xj and (yi > yj or (yi == yj and zi > zj))):
+                    ax, ay, az, bx1, by1, bz1 = xj, yj, zj, xi, yi, zi
+                else:
+                    ax, ay, az, bx1, by1, bz1 = xi, yi, zi, xj, yj, zj
+                pa, pb = (ax, ay, az), (bx1, by1, bz1)
+                dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
                 dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
                 if obstacle_model == "rooftop_knife_edge":
-                    loss = max((roof_loss_rect_db(p[e,i], p[e,j], b) for b in b_arr), default=0.0)
+                    loss = max((roof_loss_rect_db(pa, pb, b) for b in b_arr), default=0.0)
                     gain[e,i,j] = gain[e,j,i] = np.float32(G0_1M/(dist*dist)*10.0**(-loss/10.0))
                     continue
```
(Dùng `pa, pb, ax, ay, az` nhất quán cho `segment_box_hit` và kiểm tra hình trụ ở dòng 95–116; trong Warp dòng 208–211 thêm `else: roof_db = wp.max(roof_db, 1.0e6)`; trong `mission_v79.py` thêm `if self.obstacle_model_id == 3 and any(b[3] >= 0.0 for b in self.buildings): raise ValueError(...)`.)

#### Kiểm thử xác minh
- Hoán vị chỉ số `(0, 1) -> (1, 0)` trên tia sượt: NumPy và Warp khớp bit; truyền trụ với `rooftop_knife_edge` báo `ValueError` ngay cả khi mọi radio đều tắt.

---

### `D3-12` — `radio_energy_v383.py:57` tính `actual[e, u]` bỏ qua bù Kahan `comp[e, u]`

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57-69`

#### Nguyên nhân gốc
`actual[e, u] = wp.min(battery[e, u], joules)` không trừ `comp[e, u]`, trong khi phép trừ pin Kahan phía dưới dùng `value = battery[e, u] - joules - comp[e, u]`, gây lệch sổ cái năng lượng ở bước cạn pin.

#### Bằng chứng
- `radio_energy_v383.py:57` vs `63-66`.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Prefer A)**: Cả hai dùng `eff_batt = wp.max(0.0, battery[e, u] - comp[e, u])`; Fix A bổ sung `wp.clamp(actual[e, u] / joules, 0.0, 1.0)` và gán tường minh `battery[e, u] = 0.0` khi `<= 0.0`. **Chọn Fix A** (hợp nhất chung diff với `D3-19` Phần 1).

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -54,17 +54,22 @@
-    if joules<0.0:
+    if joules < -1.0e-6:
         net.overflow[e]=wp.uint8(1)
         return
-    actual[e,u]=wp.min(battery[e,u],joules)
+    if joules < 0.0:
+        joules = 0.0
+    eff_batt = wp.max(0.0, battery[e, u] - comp[e, u])
+    actual[e, u] = wp.min(eff_batt, joules)
     if dims.radio_listen_energy!=0:
-        funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
+        funded_fraction = wp.clamp(actual[e, u] / joules, 0.0, 1.0) if joules > 0.0 else 0.0
         net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
     y=-joules-comp[e,u]
     value=battery[e,u]+y
     comp[e,u]=(value-battery[e,u])-y
     battery[e,u]=wp.max(0.0,value)
     if battery[e,u]<=0.0:
+        battery[e,u]=0.0
         comp[e,u]=0.0
         net.radio_alive[e,u]=wp.uint8(0)
```

#### Kiểm thử xác minh
- Khởi tạo `battery = 1.0`, `comp = +1e-5` (còn thực `0.99999`), trừ `joules = 0.999995`: xác nhận `actual == approx(0.99999, abs=1e-7)`, `battery == 0.0`, `comp == 0.0`, `radio_alive == 0`.

---

### `D3-16` — `predict_rf_pose_v330` ngoại suy 2D không chặn biên và thiếu kiểm tra hữu hạn

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-31`, `gpu/mission_v80.py:194-198`

#### Nguyên nhân gốc
`predict_rf_pose_v330` ngoại suy tuyến tính `pos + cand * dt_s * fraction` không kiểm tra `wp.isfinite` và không hỗ trợ chặn biên `[0, world_size_m]` cho các môi trường có lá chắn/biên cứng. (Lưu ý: cả `_move_nominal_force_v284` và `_move_nominal_force_accel_v393` đều cập nhật vị trí theo Euler vận tốc không đổi `pos + cand * dt_s` nên đường thẳng khớp điểm cuối ở `fraction = 1.0`; `accel_energy_optin_v393` chỉ ảnh hưởng công suất động cơ.)

#### Bằng chứng
- `phy_motion_v330.py:27-29`.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Merged A+B)**: Cả hai thêm `world_size_m: float, clamp_bounds: int` (đặt `clamp_bounds = 0` khi `zhang_reward_no_shield=True` để khớp quỹ đạo bay vượt biên trước khi bị phạt, và `1` ở chế độ có biên). Fix A thêm `wp.isfinite(vx) and wp.isfinite(vy)` và tính `float(n.grid_w * 50.0)` thay vì cứng `1000.0`; Fix B truyền `dims: SimDimsV67` (gọn cho `D3-14`). **Hợp nhất cả hai** (xem mã nguồn hợp nhất ở mục `D3-14` bên dưới).

#### Kiểm thử xác minh
- Với `clamp_bounds=1, world_size_m=1000.0`, `x=995, vx=20, fraction=0.5`: `rf == 1000.0`; với `clamp_bounds=0`: `rf == 1005.0`; với `vx=NaN`: giữ nguyên `pos` hữu hạn.

---

### `D3-17` — `_sum_interf_v67` đọc sai kênh khi `rx_lock_direct_ack == 1`

- **Mức độ / Trạng thái**: **MEDIUM** / `ADJUDICATOR_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:46-66`

#### Nguyên nhân gốc
Dòng 57 và 64 đọc `excl + 2 * dims.n_radio` (kênh main frame) ngay cả khi `s.rx_lock_direct_ack[e, rx] == 1`, trong khi kênh của direct ACK nằm ở `excl + 3 * dims.n_radio`.

#### Bằng chứng
- `mac_v67.py:57, 64` vs `event_queue_v383.py:419-420`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Cả hai tính `locked_ch` một lần trước vòng lặp `for o in range(dims.n_radio):` dựa trên `rx_lock_direct_ack[e, rx] != wp.uint8(0)`.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -47,16 +47,18 @@ if HAS_WARP:
         s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
     ) -> float:
         tot = float(0.0)
+        locked_ch_idx = excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio
+        locked_ch = int(s.dsdv_purge_due[e, locked_ch_idx])
         for o in range(dims.n_radio):
             if o == rx or s.radio_alive[e, o] == wp.uint8(0):
                 continue
             st = int(s.state[e, o])
             main_active = st == ST_TX or st == ST_TX_ACK
-            if main_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl + 2*dims.n_radio]),int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
+            if main_active and _channel_overlaps_v323(dims.source_multichannel, locked_ch, int(s.dsdv_purge_due[e, o + 2 * dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
                 tot += _v337_main_tx_w(s, dims, e, o, tx_p) * s.gain[e, o, rx]
             ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
             for ack_k in range(ack_cap):
                 ack_idx=o+ack_k*dims.n_radio
                 ack_active=s.direct_ack_end[e,ack_idx] > s.now[e] and s.direct_ack_end[e,ack_idx] != NEVER_US
                 channel_idx=o+(3 if ack_k==0 else 4+ack_k)*dims.n_radio
-                if ack_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl+2*dims.n_radio]),int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
+                if ack_active and _channel_overlaps_v323(dims.source_multichannel, locked_ch, int(s.dsdv_purge_due[e, channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(0) or ack_k != 0):
                     tot += ack_sidecar_w_v392(s,dims,e,o,ack_k,tx_p) * s.gain[e,o,rx]
         return tot
```

#### Kiểm thử xác minh
- `route_mode=1, source_multichannel=1`, khóa direct ACK trên kênh 6 (trong khi main slot lưu kênh 1), đặt nguồn nhiễu A ở kênh 1 và B ở kênh 6; xác nhận `_sum_interf_v67` chỉ tính B.

---

### `D3-18` — Dự trữ `full_step_reserve_j` thiếu phần ACK sidecar song song (Mode 2) và `radio_rx_power_w_v345` trên V80 gốc

- **Mức độ / Trạng thái**: **MEDIUM** / `ADJUDICATOR_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-176`, `mobility/rotary_energy.py:45-79`, `scripts/gpu/radio_listen_world_v345.py:36-39`

#### Nguyên nhân gốc
`mission_v80.py:168-175` chỉ dự trữ tối đa `1.0 * dt_s` công suất PA DC và không cộng phần chênh `radio_rx_power_w_v345` (chỉ được vá riêng ở lớp con `RadioListenWorldV345`). Ở `route_mode == 2`, có tới `min(radio_n - 1, SOURCE_PHY_ACK_CAP)` ACK sidecar song song được cộng dồn vào `total_us`, nên UAV vẫn có thể cạn pin giữa bước dù đã qua preflight.

#### Bằng chứng
- `mission_v80.py:168-175` vs `radio_energy_v383.py:32, 44-45` và `radio_listen_world_v345.py:36-39`.

#### Đối chiếu Fix A vs Fix B
- **Điểm đồng thuận**: Cả hai đều chuyển phần `radio_rx_power_w_v345` vào `WarpParallelMissionV80.__init__`, xóa bản lặp trong `RadioListenWorldV345.__init__`, và truyền `pa_static_w`/`pa_slope` (từ `D3-06`).
- **Điểm khác biệt & Quyết định**:
  - Fix A ước lượng số ACK theo chu kỳ `difs_us + data_header_us + 32` (phụ thuộc giả định độ dài khung tối thiểu).
  - Fix B dùng cận trên tuyệt đối `SOURCE_PHY_ACK_CAP * max_tx_dc_w * dt_s` (chỉ tốn `<= 24 J` trên pin `180,000–270,000 J`, `< 0.013%` dung lượng, **chứng minh chắc chắn không bao giờ thiếu dự trữ**) và đề xuất tham số `radio_power_w: float | None = None` sạch trên `rotary_energy.py`.
  - **Chọn Fix B kết hợp giới hạn theo quy mô mạng `min(self.network.radio_n - 1, SOURCE_PHY_ACK_CAP)` của Fix A** để vừa chặt chẽ toán học vừa co giãn theo `n_radio`.

#### Giải pháp tối ưu đề xuất (Exact Code)
1. Trong `mobility/rotary_energy.py`, thêm `radio_power_w: float | None = None` vào `steady_full_step_reserve_j` và `accel_full_step_reserve_v393_j` (nếu `radio_power_w is None`, giữ mặc định `rf_pa_dc_power_w(tx_power_w)` để tương thích ngược).
2. Trong `gpu/mission_v80.py:166-176`:
```python
        if params.energy_full_step_preflight:
            from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
            from zhang_xue.mobility.rotary_energy import (
                steady_full_step_reserve_j, accel_full_step_reserve_v393_j,
            )
            reserve_power_w = 0.5 if (
                params.hello_power_control_v337
                or params.data_power_control_v343
                or self.network.dims.ack_power_control_v392 != 0
            ) else max(params.tx_power_w, params.ack_power_w_v373)
            max_tx_dc_w = self.pa_static_w + self.pa_slope * max(0.0, float(reserve_power_w))
            base_radio_w = (
                max(max_tx_dc_w, float(params.radio_rx_power_w_v345))
                if params.radio_listen_energy_v345 else max_tx_dc_w
            )
            max_ack_streams = min(max(0, self.network.radio_n - 1), SOURCE_PHY_ACK_CAP)
            extra_ack_w = (max_ack_streams * max_tx_dc_w) if self.network.dims.route_mode == 2 else 0.0
            radio_reserve_w = base_radio_w + extra_ack_w
            if params.accel_energy_optin_v393:
                self.full_step_reserve_j = accel_full_step_reserve_v393_j(
                    params.v_max_mps, params.a_max_mps2, params.dt_s,
                    reserve_power_w, radio_power_w=radio_reserve_w,
                )
            else:
                self.full_step_reserve_j = steady_full_step_reserve_j(
                    params.v_max_mps, params.dt_s,
                    reserve_power_w, radio_power_w=radio_reserve_w,
                )
```
3. Xóa khối cộng trùng `self.full_step_reserve_j += ...` trong `scripts/gpu/radio_listen_world_v345.py:36-39`.

#### Kiểm thử xác minh
- Khởi tạo bare `WarpParallelMissionV80` với `energy_full_step_preflight=True, radio_listen_energy_v345=True, radio_rx_power_w_v345=10.0`, đặt pin đúng bằng `full_step_reserve_j` và chạy bước tải tối đa (tốc độ tối đa + nhiều direct ACK song song + CCA busy): xác nhận cuối bước `battery >= 0.0` và `radio_alive == 1`.

---

### `D3-19` — Các lỗi kế toán năng lượng biên (dung sai âm FP32, `radio_alive` trên direct-ACK carry, trôi `tx_p` xuyên lát)

- **Mức độ / Trạng thái**: **MEDIUM** / `ADJUDICATOR_CONFIRMED` — **Wave P1**
- **Tệp mục tiêu**: `radio_energy_v383.py:54-56`, `ack_carry_energy_v392.py:15-31`, `runtime_v67.py:step()`

#### Nguyên nhân gốc
1. `radio_energy_v383.py:54-56`: `if joules < 0.0:` không có dung sai làm tròn FP32, khiến sai số `-1e-12` từ cộng/trừ carry làm chết vĩnh viễn môi trường (`net.overflow[e] = 1`).
2. `ack_carry_energy_v392.py:24-31`: thiếu `if s.radio_alive[e, r] == wp.uint8(0): return`, lệch với `_v316_direct_ack_airtime_carry` (`event_queue_v383.py:249`).
3. Trôi `tx_p`: khi `clear_accumulators=False` (gộp nhiều lát vào chung 1 cửa sổ tính tiền) mà `tx_power_w` đổi giữa các lát, carry vào và carry ra không triệt tiêu nhau.

#### Bằng chứng
- `radio_energy_v383.py:54-56`, `ack_carry_energy_v392.py:24-31`, `event_queue_v383.py:249`.

#### Đối chiếu Fix A vs Fix B
- **Phần 1 & 2 (HIGHEST CONFIDENCE — Identical)**: Cả hai đều dùng ngưỡng `joules < -1.0e-6` (clamp `[-1e-6, 0.0)` về `0.0`) và thêm `if s.radio_alive[e, r] == wp.uint8(0): return` đầu `apply_ack_carry_energy_v392`.
- **Phần 3 (DIFFER — Chọn Fix B)**: Fix B chứng minh đại số rằng khi `clear_accumulators=True`, đổi `tx_p` giữa hai bước vốn **đã chính xác tuyệt đối**. Sai số chỉ xảy ra khi `clear_accumulators=False` mà đổi `tx_power_w` giữa chừng — vốn cũng vô nghĩa về mặt kế toán vì `debit_actual_radio_v383` chỉ nhân toàn bộ `total_us` cuối cửa sổ với một `pa_dc_w` duy nhất. Do đó, chặn bằng `ValueError` ở host `runtime_v67.py:step()` (Fix B) vừa chuẩn toán học hơn vừa **không phải đổi chữ ký `_step_v67_lane`** như Fix A.

#### Giải pháp tối ưu đề xuất (Exact Code)
1. **Phần 1 (`radio_energy_v383.py:54-56`)**: Đã tích hợp trong diff của `D3-12` (`if joules < -1.0e-6: ... elif joules < 0.0: joules = 0.0`).
2. **Phần 2 (`ack_carry_energy_v392.py`)** (gộp `D3-06`, `D3-15`, `D3-19`):
```python
"""V392 per-physical ACK TX energy when main/sidecar frame spans MAC slices."""
from zhang_xue.gpu.state_v67 import (
    HAS_WARP, wp, NetworkBuffersV67, SimDimsV67, ST_TX_ACK, ST_TX, PKT_E2E_ACK,
    SOURCE_PHY_ACK_CAP, NEVER_US, TX_MAC_ACK_US,
)

if HAS_WARP:
    @wp.func
    def apply_ack_carry_energy_v392(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, r: int, carry_us: int, tx_p: float, sign: float,
    ):
        if dims.ack_power_control_v392 == 0 or s.radio_alive[e, r] == wp.uint8(0):
            return
        pa_scale = dims.pa_slope * 1.0e-6
        is_ack_main = int(s.state[e, r]) == ST_TX_ACK
        if int(s.state[e, r]) == ST_TX and int(s.next_hop[e, r]) >= 0:
            slot_ack = int(s.active_slot[e, r])
            if slot_ack >= 0 and int(s.q_type[e, r, slot_ack]) == PKT_E2E_ACK:
                is_ack_main = True
        if is_ack_main:
            s.ack_extra_energy_j_v392[e, r] += sign * (s.frame_tx_power[e, r] - tx_p) * pa_scale * float(carry_us)
        if dims.route_mode == 2:
            for ack_k in range(SOURCE_PHY_ACK_CAP):
                ack_idx = r + ack_k * dims.n_radio
                ack_end = s.direct_ack_end[e, ack_idx]
                if ack_end != NEVER_US:
                    ack_carry = wp.clamp(s.now[e] - (ack_end - TX_MAC_ACK_US), 0, TX_MAC_ACK_US)
                    s.ack_extra_energy_j_v392[e, r] += sign * (s.direct_ack_power_v392[e, ack_idx] - tx_p) * pa_scale * float(ack_carry)
```
3. **Phần 3 (`runtime_v67.py:step()`)**:
```python
        if clear_accumulators:
            self._window_tx_power_w = float(tx_power_w)
        elif hasattr(self, "_window_tx_power_w") and abs(float(tx_power_w) - self._window_tx_power_w) > 1e-12:
            raise ValueError(
                "tx_power_w must remain constant across slices within the same billing window (clear_accumulators=False)"
            )
```

#### Kiểm thử xác minh
1. Tiêm `joules = -1e-9` -> clamp về `0.0`, `overflow == 0`; tiêm `-1e-4` -> `overflow == 1`.
2. Tắt `radio_alive[0, r] = 0` khi còn `direct_ack_end != NEVER_US` -> `ack_extra_energy_j_v392[0, r] == 0.0`.
3. Gọi `step(..., tx_power_w=0.1, clear_accumulators=True)` rồi `step(..., tx_power_w=0.5, clear_accumulators=False)` -> báo `ValueError`; lặp lại với `clear_accumulators=True` -> tổng năng lượng 2 bước chính xác tới `1e-7 J`.

---

### `D3-14` — Mã hóa cứng cấu trúc 6 UAV / `gcs_id == 6` / 7 radio

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P2**
- **Tệp mục tiêu**: `gcs_rf_v323.py:10-20`, `phy_motion_v330.py:13-53`, `mission_v79.py:351-362`, `mission_v80.py:150-155, 194-215`

#### Nguyên nhân gốc
Hằng số `6` và kích thước `(self.envs, 7, 7)` được viết cứng, khiến mọi thử nghiệm `n_uav != 6` gắn sai chiều cao anten GCS cho UAV 6, đóng băng UAV `>= 6`, và lỗi kích thước buffer.

#### Bằng chứng
- `gcs_rf_v323.py:18`, `phy_motion_v330.py:27, 30, 47`, `mission_v80.py:151-155`.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Prefer B + A finite guard)**: Cả hai tham số hóa `gcs_id` trong `build_rf_positions_v323` và thay `7` bằng `r_n = int(self.network.radio_n)` trong `mission_v79.py`/`mission_v80.py`. Fix B truyền `dims: SimDimsV67` cho `phy_motion_v330.py` (đọc `dims.n_uav`, `dims.gcs_id`) gọn hơn truyền rời từng `int`; kết hợp `wp.isfinite` + `grid_w * 50.0` từ Fix A (`D3-16`).

#### Giải pháp tối ưu đề xuất (Exact Code)
```python
# gcs_rf_v323.py
    @wp.kernel
    def build_rf_positions_v323(
        logical_positions: wp.array3d(dtype=wp.float32),
        rf_positions: wp.array3d(dtype=wp.float32),
        gcs_antenna_offset_m: float,
        gcs_id: int,
    ):
        e, r = wp.tid()
        for j in range(3):
            rf_positions[e, r, j] = logical_positions[e, r, j]
        if r == gcs_id:
            rf_positions[e, r, 2] = logical_positions[e, r, 2] + gcs_antenna_offset_m
```
```python
# phy_motion_v330.py (hợp nhất D3-14 + D3-16)
    @wp.kernel
    def predict_rf_pose_v330(
        pos: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        rf: wp.array3d(dtype=wp.float32),
        state: NetworkBuffersV67,
        dims: SimDimsV67,
        fraction: float, dt_s: float, gcs_height: float,
        world_size_m: float, clamp_bounds: int,
    ):
        e, u = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for k in range(3):
            rf[e, u, k] = pos[e, u, k]
        if u < dims.n_uav and battery[e, u] > 0.0 and state.radio_alive[e, u] != wp.uint8(0):
            vx = cand[e, u, 0]
            vy = cand[e, u, 1]
            if wp.isfinite(vx) and wp.isfinite(vy):
                nx = pos[e, u, 0] + vx * dt_s * fraction
                ny = pos[e, u, 1] + vy * dt_s * fraction
                if clamp_bounds != 0:
                    nx = wp.clamp(nx, 0.0, world_size_m)
                    ny = wp.clamp(ny, 0.0, world_size_m)
                rf[e, u, 0] = nx
                rf[e, u, 1] = ny
        if u == dims.gcs_id:
            rf[e, u, 2] = pos[e, u, 2] + gcs_height

    @wp.kernel
    def capture_predicted_hello_v330(
        state: NetworkBuffersV67,
        dims: SimDimsV67,
        rf: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e, tx = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for k in range(3):
            state.route_xyz[e, tx, k] = rf[e, tx, k]
        state.hello_offer_pose[e, tx, 0] = rf[e, tx, 0]
        state.hello_offer_pose[e, tx, 1] = rf[e, tx, 1]
        if tx < dims.n_uav:
            state.hello_offer_pose[e, tx, 2] = cand[e, tx, 0]
            state.hello_offer_pose[e, tx, 3] = cand[e, tx, 1]
        else:
            state.hello_offer_pose[e, tx, 2] = 0.0
            state.hello_offer_pose[e, tx, 3] = 0.0
```
Trong `mission_v79.py:351-362` và `mission_v80.py:150-155, 194-215`: thay toàn bộ `7` bằng `r_n = int(self.network.radio_n)`, truyền `int(n.gcs_id)` cho `build_rf_positions_v323`, truyền `n.dims`, `float(n.grid_w * 50.0)`, `int(0 if p.zhang_reward_no_shield else 1)` cho `predict_rf_pose_v330`.

#### Kiểm thử xác minh
- Chạy unit test với `n_uav = 4` (`gcs_id = 4, n_radio = 5`) và `n_uav = 8` (`gcs_id = 8, n_radio = 9`); xác nhận offset anten chỉ áp dụng cho `gcs_id` và đủ `0..n_uav-1` cập nhật đúng.

---

### `D3-15` — Thiếu guard `if HAS_WARP:` làm crash khi import ở môi trường không cài Warp

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P2**
- **Tệp mục tiêu**: `ack_rf_v383.py`, `radio_energy_v383.py`, `ack_carry_energy_v392.py` + 5 tệp caller (`events_v67.py`, `event_finish_v383.py`, `event_queue_v383.py`, `mac_v67.py`, `source_overlap_v383.py`)

#### Nguyên nhân gốc
Các decorator `@wp.func`/`@wp.kernel` ở top-level thực thi ngay khi import dù `wp is None`, gây `AttributeError`; các tệp caller cũng import biểu tượng Warp ở top-level trước `if HAS_WARP:`.

#### Bằng chứng
- `ack_rf_v383.py:2-4`, `radio_energy_v383.py:6-9`, `ack_carry_energy_v392.py:2-7`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Bọc toàn bộ định nghĩa `@wp.func`/`@wp.kernel` trong `if HAS_WARP:` ở 3 tệp đích và chuyển các câu lệnh import hàm Warp vào bên trong `if HAS_WARP:` ở cả 5 tệp caller.

#### Giải pháp tối ưu đề xuất (Exact Code)
```python
# ack_rf_v383.py
from zhang_xue.gpu.state_v67 import HAS_WARP, SimDimsV67, NetworkBuffersV67, wp

if HAS_WARP:
    @wp.func
    def ack_tx_w_v383(dims: SimDimsV67, base_w: float) -> float:
        ...
```
Áp dụng tương tự cho `radio_energy_v383.py` (chuyển `from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383` vào trong `if HAS_WARP:`), `ack_carry_energy_v392.py` (đã có ở `D3-19`), và chuyển import Warp-only vào trong `if HAS_WARP:` ở `events_v67.py`, `event_finish_v383.py`, `event_queue_v383.py`, `mac_v67.py`, `source_overlap_v383.py`.

#### Kiểm thử xác minh
- Chạy subprocess với `sys.modules['warp'] = None` và import toàn bộ 8 module trên: thoát mã `0`, không lỗi `AttributeError`/`ImportError`.

---

### `D3-10` — Kernel legacy `phy.py` sai `g0` (+0.0945%), mất tính đối xứng FP32, thiếu `z >= 0` và clamp blackout ngoài biên

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P3**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy.py:21-26, 66-72, 165-189, 230-247`

#### Nguyên nhân gốc
1. Ghi cứng `g0 = 9.8902975e-5` thay vì `9.880961210318492e-5` (+0.0945%).
2. Không sắp xếp đầu mút vật lý trước `_hits_cyl_3d_wp`.
3. Dòng 187 thiếu `and wp.max(z0, z1) >= 0.0`.
4. Dòng 67–68 và 166–167 kẹp tọa độ ngoài thế giới vào ô `0..19` thay vì trả không blackout.

#### Bằng chứng
- `phy.py:25, 67-68, 166-167, 187, 243`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Cả hai vá đủ 4 điểm theo cùng một cách.

#### Giải pháp tối ưu đề xuất (Exact Code)
```python
# phy.py:21-26
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE as _US
C_LIGHT_MPS = float(_US["light_speed_m_s"])
FREQ_HZ = float(_US["frequency_hz"])
LAMBDA_M = C_LIGHT_MPS / FREQ_HZ
G0_1M = float(_US["a2a_reference_gain_1m"])
EXCESS_NLOS_LIN = float(_US["a2a_nlos_loss_linear"])
```
- Thêm `if px < 0.0 or py < 0.0 or px >= 1000.0 or py >= 1000.0: return 0` (Warp `_is_blackout_wp`) và `continue` (NumPy).
- Sửa dòng 187: `if fx * fx + fy * fy <= br * br and wp.min(z0, z1) <= bh and wp.max(z0, z1) >= 0.0:`.
- Sắp xếp đầu mút `(ax, ay, az), (bx1, by1, bz1)` trước kiểm tra hình trụ ở cả NumPy và Warp; dùng `g0 = float(G0_1M)` và `float(EXCESS_NLOS_LIN)`.

#### Kiểm thử xác minh
- Chạy `tests/test_v57_audit_and_fixes.py` + kiểm tra parity với `phy_v67` (`max_abs_err < 1e-10`), hoán vị đầu mút, đoạn thẳng đứng `z < 0`, và tọa độ `x = -10.0 / 1050.0`.

---

### `D3-11` — CPU reference `communication/channel.py` lệch chuẩn UavNetSim-v1 PHY

- **Mức độ / Trạng thái**: **MEDIUM** / `CONSENSUS_CONFIRMED` — **Wave P3**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/communication/channel.py:6-168`, `communication/common.py`

#### Nguyên nhân gốc
Thiếu kiểm tra `radio_alive` trong `_aggregate_rx_power_at` và `_compute_interference_at`, đọc `tx_power_per_radio[tx]` thay vì công suất chốt lúc bắt đầu TX trong `_refresh_carried_rx_locks`, chỉ có 1 kênh, khóa đơn (single-lock), và dùng nhiễu đỉnh (`rx_max_interf_w`) thay vì tích phân chồng lấn theo thời gian như UavNetSim-v1.

#### Bằng chứng
- `communication/channel.py:8-13, 21-26, 94-112, 129, 159`.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Merged A+B)**: Cả hai sửa ngay `radio_alive`, latch TX power/channel trên `RadioState`, thêm `_channel_overlaps` (`abs(ch1 - ch2) < 5`), và thêm chế độ opt-in `uavnetsim_overlap_phy=True` để khớp UavNetSim-v1 mà không phá các bài test lịch sử V54/V157. Giữ logic chọn kênh `r.ack_pend_channel` khi `is_ack` của Fix B.

#### Giải pháp tối ưu đề xuất (Exact Code)
```python
    def _channel_overlaps(self, ch_a: int, ch_b: int) -> bool:
        if not getattr(self, "source_multichannel", False):
            return True
        return abs(int(ch_a) - int(ch_b)) < 5

    def _aggregate_rx_power_at(self, node_id: int, channel_id: int = 1) -> float:
        total_w = 0.0
        for j in range(self.radio_n):
            if j == node_id or not self.radio_alive[j]:
                continue
            if self.radios[j].mac_state in (ST_TX_DATA, ST_TX_MAC_ACK):
                if self._channel_overlaps(channel_id, self.radios[j].tx_channel_id):
                    total_w += self.radios[j].tx_frame_power_w * self.chan_gain[j, node_id]
        return total_w

    def _compute_interference_at(self, rx: int, exclude_tx: int, channel_id: int = 1) -> float:
        interf = 0.0
        for m in range(self.radio_n):
            if m == rx or m == exclude_tx or not self.radio_alive[m]:
                continue
            if self.radios[m].mac_state in (ST_TX_DATA, ST_TX_MAC_ACK):
                if self._channel_overlaps(channel_id, self.radios[m].tx_channel_id):
                    interf += self.radios[m].tx_frame_power_w * self.chan_gain[m, rx]
        return interf
```
Trong `_start_tx`: chốt `r.tx_frame_power_w = float(self.tx_power_per_radio[tx])` và `r.tx_channel_id = int(getattr(r.active_pkt, "channel_id", 1)) if (not is_ack and r.active_pkt is not None) else int(r.ack_pend_channel)`; trong `_refresh_carried_rx_locks`: dùng `self.radios[tx].tx_frame_power_w` và `self.radios[tx].tx_channel_id`. Khi `uavnetsim_overlap_phy=True`, tích phân năng lượng tín hiệu & nhiễu theo từng khoảng thời gian giống `source_overlap_v383.py` và đánh giá SINR độc lập cho mọi `rx` tại `_finish_tx`.

#### Kiểm thử xác minh
1. Tắt `radio_alive[j] = False` giữa TX và đổi `tx_power_per_radio[tx]` -> `_aggregate_rx_power_at` bỏ qua radio chết, `_refresh_carried_rx_locks` giữ công suất chốt.
2. Chạy va chạm chồng lấn 10% với `uavnetsim_overlap_phy=True`: khớp SINR với `third_party/UavNetSim/phy/channel.py` và Warp `route_mode == 2`.

---

### `D3-13` — 4 kernel năng lượng legacy chưa bị xóa vẫn import được kèm lỗi tiềm ẩn

- **Mức độ / Trạng thái**: **LOW** / `CONSENSUS_CONFIRMED` — **Wave P3**
- **Tệp mục tiêu**: `radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`

#### Nguyên nhân gốc
4 kernel cũ (0 caller active, đã được thay bởi `radio_energy_v383.py`) vẫn còn thiếu `battery <= 0` return, dùng `tx_airtime` thay vì `tx_union_airtime_us_v388`, log năng lượng chưa được cấp quỹ, cứng `0.1 W`/`5.0e-6`, thiếu kiểm tra airtime âm, và thiếu chặn trên `e_max_j`.

#### Bằng chứng
- Xác minh trực tiếp trong 4 tệp và grep toàn repo cho thấy 0 caller.

#### Đối chiếu Fix A vs Fix B
- **AGREE (Merged A+B)**: Vá đủ các lỗi trên cả 4 kernel; chọn ghi chú `DEPRECATED` trong docstring (Fix B) thay vì phát `DeprecationWarning` lúc import (Fix A) để tránh làm hỏng `pytest -W error`, đồng thời xóa `compensation = 0.0` khi clamp vào `0.0` hoặc `e_max_j` (Fix A).

#### Giải pháp tối ưu đề xuất (Exact Code)
- `radio_listen_v345.py`: trả sớm khi `radio_alive == 0 or battery <= 0.0`, dùng `tx_union_airtime_us_v388` khi `> 0`, log `wp.min(wp.max(0.0, battery - comp), joules)`.
- `ack_power_v373.py`: kiểm tra `total_us < 0 or hello_us < 0 or data_us < 0 or ack_us < 0`, dùng `net.tx_power_current[e]` và `pa_slope * 1.0e-6`, clamp `battery = wp.clamp(t, 0.0, e_max_j)` và xóa `comp` khi chạm biên.
- `hello_power_v337.py` & `data_power_v343.py`: thêm `e_max_j: float`, clamp `battery = wp.clamp(t, 0.0, e_max_j)` và xóa `comp` khi chạm biên.

#### Kiểm thử xác minh
- Unit test trực tiếp 4 kernel với `battery = e_max_j` + `delta < 0` (không vượt `e_max_j`), và `radio_listen_v345` với `battery = 0.0, radio_alive = 1` (tắt radio ngay, log `0.0`).

---

### `D3-20` — `communication/common.py:is_in_blackout` thiếu kiểm tra biên ngoài thế giới cho Manhattan

- **Mức độ / Trạng thái**: **LOW** / `ADJUDICATOR_CONFIRMED` — **Wave P3**
- **Tệp mục tiêu**: `research/zhang_xue/src/zhang_xue/communication/common.py:224-227`

#### Nguyên nhân gốc
`common.py` kẹp tọa độ ngoài `[0, grid_w * cell_size_m)` vào ô biên thay vì trả `False` như `phy_v67.py:55, 138`.

#### Bằng chứng
- `communication/common.py:224-227` vs `phy_v67.py:55, 138`.

#### Đối chiếu Fix A vs Fix B
- **HIGHEST CONFIDENCE (Identical)**: Cùng thêm kiểm tra biên `[0, grid_w * cell_size_m)` và dùng `math.floor`.

#### Giải pháp tối ưu đề xuất (Exact Code)
```diff
--- a/research/zhang_xue/src/zhang_xue/communication/common.py
+++ b/research/zhang_xue/src/zhang_xue/communication/common.py
@@ -221,7 +221,10 @@ def is_in_blackout(
             if dx * dx + dy * dy <= radius_m ** 2:
                 return True
         return False
-    cx = max(0, min(grid_w - 1, int(pos[0] // cell_size_m)))
-    cy = max(0, min(grid_w - 1, int(pos[1] // cell_size_m)))
+    x, y = float(pos[0]), float(pos[1])
+    if x < 0.0 or y < 0.0 or x >= grid_w * cell_size_m or y >= grid_w * cell_size_m:
+        return False
+    cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
+    cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
     return any(abs(cx - int(region[0])) + abs(cy - int(region[1])) <=
                (int(region[2]) if len(region) == 3 else manhattan_r) for region in centers)
```

#### Kiểm thử xác minh
- Với blackout tại `(0, 0)` bán kính `1`, kiểm tra `is_in_blackout((-50.0, 10.0), ...)` và `is_in_blackout((1000.0, 10.0), ...)` đều trả `False`, khớp `phy_v67.py`.

---

## 3. Hướng Dẫn Quyết Định Cho Các Mục Đánh Đổi Thiết Kế (`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`)

| ID | Hành vi hiện tại | Khuyến nghị quyết định & cách trình bày trong nghiên cứu |
|---|---|---|
| **T3-01** | Mô hình PA DC tuyến tính (`0.5 + 5.0 * P_tx`) và các mở rộng PHY opt-in (RX/IDLE listen, rooftop diffraction, chiều cao anten GCS) so với UavNetSim chỉ trừ `0.1 W` RF (`phy.py:10-15`). | **Giữ mặc định cho thực nghiệm phần cứng + bật cấu hình đối chứng UavNetSim thuần RF**: Nhờ `D3-06`, cung cấp rõ 2 preset: `"linear_pa_dc"` (`pa_static_w=0.5, pa_slope=5.0`) và `"uavnetsim_rf_only"` (`pa_static_w=0.0, pa_slope=1.0`). Ghi rõ cấu hình PA, listen power, diffraction và độ cao anten GCS trong mục Methodology của bài báo. |
| **T3-02** | Làm mới snapshot PHY toàn cục mỗi 10 ms trong `phy_motion_v330.py` thay vì đánh giá lười theo sự kiện của UavNetSim. | **Giữ nguyên** để đảm bảo vector hóa song song trên GPU/Warp. Sau khi vá `D3-02` và `D3-16`, các chuyển tiếp blackout/chết radio chính xác ngay ở độ phân giải 10 ms; tiếp tục mô tả là xấp xỉ rời rạc 10 ms thay vì tương đương từng bit với SimPy. |
| **T3-03** | Cộng dồn thời lượng phát TX cho các ACK sidecar song song ở `route_mode == 2` (`radio_energy_v383.py:3-4, 43`). | **Giữ nguyên** để bảo toàn độ trung thực với `Phy.unicast()` của UavNetSim-v1 (trong khi `tx_union_airtime_us_v388` vẫn dùng cho phần thời gian nghe bổ sung). Bản vá `D3-18` đảm bảo dự trữ preflight không bao giờ bị vi phạm. |
| **T3-04** | Bỏ qua `_update_phy` sau bước di chuyển ở `t = 1.0` khi bật `source_dynamic_phy_v330=True` (`mission_v80.py:361-365`). | **Giữ nguyên** như tài liệu để tránh ghi đè ngầm bộ nhớ đệm 100 ms / 1 m theo từng liên kết. Bản vá `D3-02` đảm bảo mọi sự kiện vượt blackout hoặc cạn pin đều cập nhật ngay ở lát `0` của bước kế tiếp. |
| **T3-05** | Bộ bảo vệ `wp.max(1, duration)` chống chia cho 0 trong `_source_frame_sinr_v319`. | **Giữ nguyên** — bảo vệ an toàn FP32 không tốn chi phí; mọi thời lượng khung vật lý đều dương chặt. |

---

## 4. Cổng Xác Minh Đa Nền Tảng (Cross-Backend Verification Gate)

Sau mỗi đợt triển khai (**P0 -> P1 -> P2 -> P3**):
1. Chạy toàn bộ test hồi quy mới và bộ test đối chứng `third_party/UavNetSim/` trên **cả `device="cpu"` và `device="cuda:0"`**, xác nhận sai lệch FP32 $\le 10^{-6}$ (hoặc khớp bit ở các kernel hình học/blackout).
2. Xác nhận **không có `.numpy()` sync** phát sinh trong vòng lặp bước nóng và kích thước `NetworkBuffersV67` **không tăng** (chỉ thêm 1 trường scalar `pa_slope: wp.float32` vào `SimDimsV67`).
3. Xác nhận không có tệp module nào vượt ngưỡng `500` LOC.
