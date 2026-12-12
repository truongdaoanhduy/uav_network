# Kế Hoạch Khắc Phục Tối Ưu Domain 2 (D2 Optimal Fix Plan) — Sensing, DS Belief Map, Target Verification, Blackout Buffering/AoI & Fusion

- **Vai trò**: Domain 2 Fix Synthesizer (Hợp nhất & Thẩm định giữa Fix Plan A và Fix Plan B)
- **Mã nguồn mục tiêu**: `/working_dir/c_1576c711e877ab7e/work_v394/UAV_NETWORK_V394_SOURCE`
- **Tài liệu đầu vào**:
  - Báo cáo thẩm định: `/working_dir/c_1576c711e877ab7e/audit_out/adjudication/D2_adjudicated.md`
  - Phương án A: `/working_dir/c_1576c711e877ab7e/audit_out/fixes/D2_fixA.md`
  - Phương án B: `/working_dir/c_1576c711e877ab7e/audit_out/fixes/D2_fixB.md`
- **Hệ quy chiếu khoa học bắt buộc**:
  1. **Zhang et al. (2024)** (*IEEE TIV*, Vol. 9, No. 2): Nền tảng chính cho bản đồ niềm tin DS ($\Theta = \{F, E\}$, $m_f = m_e = 0.80$, Eq. 2, Eq. 14–17 đếm tích lũy + hợp nhất elementwise MAX + công thức đóng DS, ngưỡng phát hiện $\tau = 0.95$ không dùng trần bất định, phần thưởng Eq. 27–29).
  2. **Xue et al. (2026)** (*Electronics* 2026, 15, 1875): **CHỈ** áp dụng cơ chế vùng mù (blackout zone) — bản đồ che khuất tĩnh $\Phi(u,v)=1$, lưu đệm cục bộ kèm mốc thời gian $t_s$, bộ đếm thời gian lưu trú trong vùng mù $\theta_t^k$ theo từng UAV (Eq. 8, 15, 20), tải lên trễ khi thoát vùng mù với chiết khấu khối lượng niềm tin theo độ tươi $\psi(t_{\text{rx}}, t_s) = \exp(-\eta(t_{\text{rx}} - t_s))$ (Eq. 9), và cấm xác minh mục tiêu bên trong vùng mù (Section 3.1.4 & Ràng buộc C3 / Eq. 18).
  3. **Bất biến thực thi**: Tương đương tuyệt đối giữa Warp CPU và CUDA/GPU, không race condition trên lưới song song, ổn định số học FP32 trên toàn miền đếm `[0, 65535]`, và giữ vệ sinh mô-đun `<= 500` LOC.

---

## 1. Bảng Tổng Hợp Điều Hành (Executive Summary)

- **Tổng số lỗi đã xác nhận**: **21 lỗi** (`17 CONSENSUS_CONFIRMED` + `4 ADJUDICATOR_CONFIRMED`) — gồm **7 CRITICAL**, **5 HIGH**, **7 MEDIUM**, **2 LOW**.
- **Mức độ đồng thuận Fix A vs Fix B**: **15/21 đồng thuận hoàn toàn (`HIGHEST CONFIDENCE`)**, **6/21 đồng thuận mục tiêu nhưng khác chiến lược kỹ thuật (`MERGED` / chọn phương án vượt trội)**.
- **Hạng mục thiết kế có chủ đích / đánh đổi nghiên cứu**: **4 hạng mục** (`D2R-02` – `D2R-05`) kèm Hướng dẫn ra quyết định tại Mục 3; **1 cảnh báo sai đã loại bỏ** (`D2R-01`).

| Bug ID | Mức độ | Khả năng chạm tới (Reachability) | Đồng thuận Fix A vs Fix B | Tệp:Dòng mục tiêu | Đợt triển khai (Wave) |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **D2-01** | **CRITICAL** | Production (mọi lượt chạy Zhang-MAX / V364 / Neighbor82) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79_parameters.py:15-16, 183-184`; `mission_v79_kernels.py:345-346` | **P0** |
| **D2-02** | **CRITICAL** | Production (mọi lượt Warp có `ds_aoi_eta > 0`; lệch CPU-Warp) | **PARTIAL — MERGED** (Fix B `_xue_discounted_count_v395` + Fix A guard đọc & clamp) | `mission_v79_ds.py`; `mission_v79_kernels.py:281-284, 329-355`; `dempster_shafer.py:257-292` | **P0** |
| **D2-03** | **CRITICAL** | Production (`WarpParallelMissionV288`, `RadioListenWorldV345`, `local_weight > 0`) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v288.py:48-89, 127-140`; `mission_v79_kernels.py:399-422` | **P0** |
| **D2-04** | **CRITICAL** | Production khi `static_raw_count=False` & `ds_aoi_eta > 0` | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v288.py:48-89, 130-135`; `gcs_information_gain_v387.py:26-54` | **P0** |
| **D2-05** | **CRITICAL** | Production (mọi thực thể `WarpParallelMissionV79/V80/V288/V345`) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79.py:148`; `mac_delivery_v383.py:157-173`; `inject_v67.py:54-73` | **P0** |
| **D2-06** | **CRITICAL** | Production (`train_one_hop_power_v365.py:390-393` khi `network_info_gain=False`) | **PARTIAL — MERGED** (Fix A HWM đơn điệu + Fix B chuẩn hóa `/256`, trần 8 & fail-closed) | `state_v67.py`; `mac_delivery_v383.py:182-204`; `train_one_hop_power_v365.py:390-393` | **P0** |
| **D2-07** | **CRITICAL** | Production (`WarpParallelMissionV288`, `RadioListenWorldV345`) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v80.py:27`; `mission_v288.py:79-88, 144-147` | **P0** |
| **D2-08** | **HIGH** | Production CUDA (`network_information_gain_reward_v387=True`) | **PARTIAL — MERGED** (Fix B `last_step/ep` trên GPU + Fix A tổng FP64 & bảo toàn bước cuối) | `gcs_information_gain_v387.py:26-71`; `one_hop_world_v365.py:149-152, 170-174` | **P1** |
| **D2-09** | **HIGH** | Production (mọi caller cùng thiết bị CPU-CPU / CUDA-CUDA) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `zhang_local_ds_v280.py:70`; `zhang_eq26_footprint_v287.py:99` | **P1** |
| **D2-10** | **HIGH** | Production (thiếu $\theta_t^k$ trên mọi Warp world); V79-only (TX mask) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** *(chọn tách tệp `blackout_aoi_v395.py` của Fix B)* | `blackout_aoi_v395.py` *(mới)*; `mission_v79.py:101, 171-209, 401`; `mission_v80.py:362` | **P1** |
| **D2-11** | **HIGH** | Production khi `static_raw_count=False` & `ds_aoi_eta > 0` | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79_kernels.py:423-462` | **P1** |
| **D2-12** | **HIGH** | Production (`mac_delivery_v383.py` & `_reward_v79` mỗi gói GCS) | **PARTIAL — MERGED** (Fix A `gcs_trigger_gen/rx_us` + Fix B `old_g < 0` + Cả hai mục 1) | `state_v67.py`; `mac_delivery_v383.py:164-212`; `mission_v79_kernels.py:434-437` | **P1** *(mục 3 đi kèm P0 `D2-05`)* |
| **D2-13** | **MEDIUM** | Đường ống CPU tham chiếu & `observations.py` | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `dempster_shafer.py:183, 215-254, 257-293, 311-312, 342-358`; `observations.py:18-35` | **P2** |
| **D2-14** | **MEDIUM** | Kịch bản kiểm chứng / oracle số học ngoại tuyến | **FULL AGREEMENT (HIGHEST CONFIDENCE)** *(chọn tỉ lệ hóa cap của Fix B)* | `v149_ds_reference.py:9-40` | **P2** |
| **D2-15** | **MEDIUM** | Production (tham số mặc định `GPUWorldV79Params` & `DSCorrelationMitigator`) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79.py:88-89`; `ds_correlation_mitigation.py:142-143` | **P2** |
| **D2-16** | **MEDIUM** | Production Warp (`_ds_v79` chạy mỗi bước; nhánh bất đối xứng khi `mf != me`) | **PARTIAL — MERGED** (Fix B `wp.float64` vô hướng + Fix A guard `logmf/logme`) | `mission_v79_ds.py:15-62` | **P0** *(tiền đề cho `D2-02`)* |
| **D2-17** | **MEDIUM** | Mô-đun thử nghiệm CPU (`ds_correlation_mitigation.py`) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `ds_correlation_mitigation.py:60-153` | **P2** |
| **D2-18** | **MEDIUM** | Legacy `scene_v240=False`, quét `fov_radius_m`, `episode >= 524288` | **PARTIAL — FIX B PREFERRED** (Fix B xử lý triệt để cả FoV occlusion coupling) | `mission_v79_kernels.py:226, 272`; `sensing_v267.py:10-23`; `mission_rng_v249.py:25-37, 56` | **P2** |
| **D2-19** | **MEDIUM** | Production khi `static_raw_count=False` (mặc định) | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79_parameters.py:183-184`; `mission_v79_kernels.py:296-297`; `inject_v67.py:66-67` | **P2** *(guard tham số ở P0)* |
| **D2-20** | **LOW** | Quỹ đạo không shield (`zhang_reward_no_shield=True`) chạm biên `1000.0` | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `mission_v79_kernels.py:215`; `zhang_local_ds_v280.py:26-27` | **P3** |
| **D2-21** | **LOW** | Harness chẩn đoán & tiện ích CPU | **FULL AGREEMENT (HIGHEST CONFIDENCE)** | `peer_ds_evidence_v340.py:51-86`; `aoi_metrics.py`; `coverage_metrics.py`; `keyed_rng.py`; `gimbal_cone.py` | **P3** |

### Thứ tự triển khai theo Đợt (Implementation Waves)
- **Wave P0 (8 lỗi: `D2-16`, `D2-05` + `D2-12#3`, `D2-01`, `D2-02`, `D2-03`, `D2-04`, `D2-06`, `D2-07`)**: Xử lý toàn bộ lõi toán học DS, kiến trúc chiết khấu Xue Eq. (9), hợp nhất Zhang Eq. (16) MAX, ràng buộc C3 vùng mù và các lỗ hổng farm phần thưởng nghiêm trọng.
- **Wave P1 (5 lỗi: `D2-08`, `D2-09`, `D2-10`, `D2-11`, `D2-12#1,#2`)**: Khắc phục crash CUDA, ghi đè bộ đệm scratch, bổ sung bộ đếm $\theta_t^k$ + chặn TX trong vùng mù V79, chốt vĩnh viễn `tp_active` và sửa lỗi AoI xác nhận trễ trên MAC.
- **Wave P2 (6 lỗi: `D2-13`, `D2-14`, `D2-15`, `D2-17`, `D2-18`, `D2-19`)**: Đồng bộ CPU reference với Warp, khôi phục mặc định Zhang Table II ($\tau = 0.95$), sửa RNG sensing và chống zero-trap UQ8.8.
- **Wave P3 (2 lỗi: `D2-20`, `D2-21`)**: Chuẩn hóa biên `[0, 1000)` và kiểm định đầu vào harness/tiện ích.

---

## 2. Chi Tiết Giải Pháp Tối Ưu Cho Từng Lỗi (D2-01 đến D2-21)

---

### D2-01 — Loại trừ lẫn nhau giữa Zhang Eq. (16) MAX Fusion và chiết khấu độ tươi AoI Xue Eq. (9)
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
`validate_v79_params` (`mission_v79_parameters.py:15-16, 183-184`) ném `ValueError` khi bật đồng thời `zhang_max_fusion_v364=True` (hoặc `static_raw_count=True`) với `ds_aoi_eta != 0.0`, do mã cũ đánh đồng AoI với suy giảm EWMA tại chỗ trên số đếm UQ8.8 thay vì chiết khấu khối lượng tại thời điểm tải lên từ `ledger_rx_age_s` theo Xue Eq. (9).

#### 2. Bằng chứng
- `mission_v79_parameters.py:15-16`: `if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0): raise ValueError(...)`
- `mission_v79_parameters.py:183-184`: `if self.static_raw_count and self.ds_aoi_eta != 0.0: raise ValueError(...)`
- `mission_v79_kernels.py:345-346`: ép `weight = 1.0` khi `static_raw_count != 0`, khiến mọi lượt chạy Zhang-MAX có $\psi \equiv 1.0$.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai phương án đều bỏ điều kiện cấm `ds_aoi_eta != 0.0` cho `zhang_max_fusion_v364=True` và `static_raw_count=True`, đồng thời chuyển dòng 183–184 thành chốt an toàn (fail-closed) cấm `static_raw_count=False` khi `ds_aoi_eta == 0.0` (ngăn tràn trần UQ8.8 `255.996` của `D2-19`).

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:13-16, 183-184`**
```python
# BEFORE (lines 13-16):
    if type(self.zhang_max_fusion_v364) is not bool:
        raise ValueError("zhang_max_fusion_v364 must be boolean")
    if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
        raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")

# AFTER:
    if type(self.zhang_max_fusion_v364) is not bool:
        raise ValueError("zhang_max_fusion_v364 must be boolean")
    if self.zhang_max_fusion_v364 and not self.static_raw_count:
        raise ValueError("Zhang Eq. (16) MAX fusion requires static_raw_count=True (raw uint16 counts); Xue Eq. (9) AoI uses ledger_rx_age_s")
```
```python
# BEFORE (lines 183-184):
    if self.static_raw_count and self.ds_aoi_eta != 0.0:
        raise ValueError("raw uint16 counts cannot be decayed; AoI uses timestamps")

# AFTER (coupled with D2-02 & D2-19):
    # Raw uint16 counts support Xue Eq. (9) upload-delay mass discounting via ledger_rx_age_s
    # when ds_aoi_eta > 0.0. Legacy UQ8.8 mode (static_raw_count=False) saturates at 255.996 when eta == 0.0.
    if not self.static_raw_count and self.ds_aoi_eta == 0.0:
        raise ValueError("UQ8.8 mode (static_raw_count=False) requires ds_aoi_eta > 0.0; use static_raw_count=True for eta == 0.0")
```

#### 5. Kiểm thử xác minh
- `test_d2_01_zhang_max_with_xue_eta_allowed`: Khởi tạo `GPUWorldV79Params(zhang_max_fusion_v364=True, static_raw_count=True, ds_aoi_eta=0.02)`, gọi `validate()` và chạy bước trên cả Warp CPU và CUDA; kiểm tra `zhang_max_fusion_v364=True, static_raw_count=False` vẫn ném `ValueError`.
- `test_d2_01_zhang_max_zero_eta_parity`: Xác minh `eta=0.0` giữ nguyên kết quả bitwise giống Zhang Eq. (16)–(17).

---

### D2-02 — Chiết khấu khối lượng Xue Eq. (9) bị thay bằng suy giảm EWMA liên tục sau tải lên; `ledger_rx_age_s` chết trong Warp
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
`mac_delivery_v383.py:163, 173` ghi độ trễ tải lên `ledger_rx_age_s = rx_now_s - gen` nhưng không có kernel Warp nào đọc mảng này. Thay vào đó, `_fuse_uq88_v364:345-346` suy giảm liên tục theo `t - ledger_gen` trên số đếm, gây: (1) xói mòn dữ liệu đã tải lên GCS theo thời gian, (2) sai số đại số **+38.20%** trên một quan sát đơn ($1 - (1-0.8)^{0.5} = 0.5528$ so với Xue Eq. 9 $0.5 \times 0.8 = 0.4000$), và (3) lệch kết quả giữa CPU (`observations.py:31`) và Warp.

#### 2. Bằng chứng
- `grep -rn "ledger_rx_age_s"` xác nhận 0 lượt đọc trong mọi kernel Warp.
- Kiểm chứng số tại $m_f=0.80, \psi=0.50$: chiết khấu đếm cho `0.552786` vs chiết khấu khối lượng Xue Eq. (9) `0.400000` (**+38.20%**).

#### 3. Đối chiếu Fix A vs Fix B
- **Đồng thuận**: Cả hai đều đọc `ledger_rx_age_s` làm độ trễ tải lên một lần $\Delta t_{\text{rx}}$ (không suy giảm sau giao nhận), giữ nguyên Zhang Eq. (16)–(17) khi `eta <= 0`, và dùng `_discount_ds_mass` + `_combine_ds_masses` cho chế độ `sum` khi `eta > 0`.
- **Khác biệt & Hợp nhất tối ưu**:
  - **Fix A** tính trực tiếp $f_p^*, e_n^*$ rồi ghép $(f_p^*, 0, u_p^*)$ với $(0, e_n^*, u_n^*)$ ngay trong `_fuse_uq88_v364` (~90 dòng, khiến `mission_v79_kernels.py` vượt xa giới hạn 500 LOC do tệp hiện đã 499 LOC).
  - **Fix B** tách hàm tương đương số đếm khử triệt tiêu `_xue_discounted_count_v395` sang `mission_v79_ds.py`:
    $$c_{\text{eq}} = \frac{\ln\bigl(1 - \psi(1 - (1-m)^c)\bigr)}{\ln(1 - m)}$$
    **Về đại số, Fix A và Fix B cho kết quả hoàn toàn đồng nhất 100%**, nhưng Fix B ngắn gọn hơn, giữ `mission_v79_kernels.py <= 500` LOC, dùng `_ds_v79` dịch log FP64 thống nhất, và khớp 1-1 với hàm CPU `_xue_discounted_count_py`.
  - **Hợp nhất**: Chọn **kiến trúc `_xue_discounted_count_v395` của Fix B**, kết hợp **chốt đọc `0.0 if receiver == org` và kẹp `[0.0, 1.0]` trong `_combine_ds_masses` của Fix A** + **ghi `ledger_rx_age_s[e, u, u, cid] = wp.float16(0.0)` khi tự cảm biến của Fix B**.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py` (thêm trong `if HAS_WARP:`)**
```python
    @wp.func
    def _xue_discounted_count_v395(raw_cnt: float, rx_age_s: float, eta: float, logm: wp.float64) -> float:
        """Exact Xue Eq. (9) upload-delay mass discount mapped to equivalent DS count.
        Solves 1 - (1 - m)^c_eq = psi * (1 - (1 - m)^c), psi = exp(-eta * rx_age_s).
        Short-circuits to raw_cnt when eta <= 0 or rx_age_s <= 0 (exact Zhang Eq. 16).
        """
        if raw_cnt <= 0.0:
            return 0.0
        if eta <= 0.0 or rx_age_s <= 0.0:
            return raw_cnt
        eta_age = eta * rx_age_s
        psi = wp.exp(-eta_age)
        x = wp.float32(wp.float64(raw_cnt) * logm)
        m_raw = _neg_expm1_v79(x)
        disc_m = psi * m_raw
        logm_f32 = wp.float32(logm)
        if disc_m <= 0.5:
            return wp.log(wp.max(1.0e-37, 1.0 - disc_m)) / logm_f32
        one_minus_psi = _neg_expm1_v79(-eta_age)
        u_raw = wp.exp(wp.max(-80.0, x))
        one_minus_disc = one_minus_psi + psi * u_raw
        return wp.log(wp.max(1.0e-37, one_minus_disc)) / logm_f32

    @wp.func
    def _discount_mass_v395(m: wp.vec3, psi: float) -> wp.vec3:
        w = wp.clamp(psi, 0.0, 1.0)
        if w >= 1.0:
            return m
        if w <= 0.0:
            return wp.vec3(0.0, 0.0, 1.0)
        mf = w * m[0]
        me = w * m[1]
        mu = wp.max(0.0, 1.0 - mf - me)
        return wp.vec3(mf, me, mu)

    @wp.func
    def _combine_ds_masses_v395(a: wp.vec3, b: wp.vec3) -> wp.vec3:
        at = wp.clamp(a[0], 0.0, 1.0)
        af = wp.clamp(a[1], 0.0, 1.0)
        au = wp.clamp(a[2], 0.0, 1.0)
        bt = wp.clamp(b[0], 0.0, 1.0)
        bf = wp.clamp(b[1], 0.0, 1.0)
        bu = wp.clamp(b[2], 0.0, 1.0)
        tt = at * bt + at * bu + au * bt
        ff = af * bf + af * bu + au * bf
        uu = au * bu
        z = tt + ff + uu
        if z <= 1.0e-20:
            return wp.vec3(0.0, 0.0, 1.0)
        return wp.vec3(tt / z, ff / z, uu / z)
```

**2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:281-284, 329-355`**
```python
# Lines 281-284 (self-origin sensing explicitly zeroes rx_age):
                    net.ledger_pos[e, u, u, cid] = wp.uint16(np_v)
                    net.ledger_neg[e, u, u, cid] = wp.uint16(nn_v)
                    net.ledger_gen[e, u, u, cid] = wp.int16(t)
                    net.ledger_rx_age_s[e, u, u, cid] = wp.float16(0.0)
                    continue
```
```python
# Lines 329-355 (unified _fuse_uq88_v364):
    @wp.func
    def _fuse_uq88_v364(
        net: NetworkBuffersV67, e: int, receiver: int, cid: int, t: int,
        logmf: wp.float64, logme: wp.float64, eta: float, static_raw_count: int,
        zhang_max: int,
    ) -> wp.vec3:
        if static_raw_count != 0:
            if zhang_max == 0 and eta > 0.0:
                acc = wp.vec3(0.0, 0.0, 1.0)
                for org in range(N_UAV):
                    if net.ledger_gen[e, receiver, org, cid] < 0:
                        continue
                    rp = float(net.ledger_pos[e, receiver, org, cid])
                    rn = float(net.ledger_neg[e, receiver, org, cid])
                    if rp + rn <= 0.0:
                        continue
                    rx_age = 0.0 if receiver == org else wp.max(0.0, float(net.ledger_rx_age_s[e, receiver, org, cid]))
                    single = _ds_v79(rp, rn, logmf, logme)
                    acc = _combine_ds_masses_v395(acc, _discount_mass_v395(single, wp.exp(-eta * rx_age)))
                return acc
            p = float(0.0)
            n = float(0.0)
            for org in range(N_UAV):
                if net.ledger_gen[e, receiver, org, cid] < 0:
                    continue
                rx_age = 0.0 if receiver == org else wp.max(0.0, float(net.ledger_rx_age_s[e, receiver, org, cid]))
                positive = _xue_discounted_count_v395(float(net.ledger_pos[e, receiver, org, cid]), rx_age, eta, logmf)
                negative = _xue_discounted_count_v395(float(net.ledger_neg[e, receiver, org, cid]), rx_age, eta, logme)
                if zhang_max != 0:
                    p = wp.max(p, positive)
                    n = wp.max(n, negative)
                else:
                    p += positive
                    n += negative
            return _ds_v79(p, n, logmf, logme)
        # Legacy UQ8.8 EWMA mode (static_raw_count == 0)
        p = float(0.0)
        n = float(0.0)
        for org in range(N_UAV):
            if net.ledger_gen[e, receiver, org, cid] < 0:
                continue
            age = wp.max(0.0, float(t - int(net.ledger_gen[e, receiver, org, cid])))
            weight = wp.exp(-eta * age) * (1.0 / 256.0)
            p += float(net.ledger_pos[e, receiver, org, cid]) * weight
            n += float(net.ledger_neg[e, receiver, org, cid]) * weight
        return _ds_v79(p, n, logmf, logme)
```

#### 5. Kiểm thử xác minh
- `test_d2_02_xue_eq9_single_obs_exact`: Tiêm `(pos=1, neg=0)` tại GCS với `rx_age_s = ln(2)/0.02` ($\psi=0.50, m_f=0.80$). Xác nhận Warp CPU, Warp CUDA và CPU `fuse_provenance_counts` đều trả `m(F) == 0.400000 ± 1e-5` (không phải `0.552786`).
- `test_d2_02_no_post_delivery_decay`: Chạy thêm 500 bước không có gói mới; xác nhận `m(F), m(E), m(U)` tại GCS bất biến tuyệt đối.
- `test_d2_02_fresh_dominates_stale_zhang_max`: Nguồn 0 có `(pos=3, rx_age=100s)`, nguồn 1 có `(pos=2, rx_age=0.01s)`; xác nhận nguồn tươi thắng thế trong Zhang MAX.

---

### D2-03 — Vi phạm ràng buộc cấm xác minh trong vùng mù (`Xue C3 / Eq. 18`) tại `mission_v288.py` và `_reward_v79`
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
`_compute_zhang_reward_v288` (`mission_v288.py:64-88`) tính thưởng nhận thức $r_1$ (`OMEGA1_V288 = 30.0`) và thưởng xác minh mục tiêu $r_2$ (`OMEGA2_V288 = 10.0`) trực tiếp từ sổ cái cục bộ riêng của từng UAV (`ledger_pos[e, u, u, c]`) mà không kiểm tra vùng mù hay yêu cầu đồng bộ lên GCS. Tương tự, `_reward_v79:399-412` cộng điểm phủ cục bộ cho UAV đang ở trong vùng mù.

#### 2. Bằng chứng
- `mission_v288.py:64-88`: đọc thẳng `net.ledger_pos[e, u, u, c]` không gọi `_in_blackout_v67` và không kiểm tra `receiver = N_UAV`.
- `one_hop_reward_v393.py:31-33`: chỉ vô hiệu hóa thưởng oracle này ở chế độ `gcs_delivered_v393` (`local_weight = 0.0`); các chế độ mặc định vẫn trả thưởng xác minh ngay trong vùng mù.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đều thêm cờ bật mặc định (`enforce_xue_blackout_c3: bool = True`), đánh giá xác minh trên sổ cái GCS (`_fuse_uq88_v364(..., N_UAV, ...)`) khi C3 bật, và bỏ qua UAV đang có `blackout_aoi_steps[e, u] > 0` trong vòng lặp phủ cục bộ của `_reward_v79` (tái sử dụng bộ đệm từ `D2-10`, không tính lại `_in_blackout_v67` 400 lần).
- **Lựa chọn chi tiết**: Giữ nhánh `enforce_xue_blackout_c3 == 0` của Fix A (oracle thuần Zhang khi chủ động tắt C3 để làm ablation), đồng thời giữ toàn bộ tính nhất quán UQ8.8 decay (`D2-04`) và `truth_only`/`once_per_cell` (`D2-07`).

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-89, 127-140`** *(tích hợp `D2-03`, `D2-04`, `D2-07`)*
```python
    @wp.kernel
    def _compute_zhang_reward_v288(
        net: NetworkBuffersV67,
        truth: wp.array2d(dtype=wp.uint8),
        ep_step: wp.array(dtype=wp.int32),
        prev_u: wp.array2d(dtype=wp.float32),
        above: wp.array2d(dtype=wp.uint8),
        deltas: wp.array2d(dtype=wp.float32),
        crossings: wp.array2d(dtype=wp.uint8),
        blocked: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        logmf: wp.float64, logme: wp.float64, eta: float, threshold: float,
        zhang_max: int, static_raw_count: int, once_per_cell: int,
        require_truth: int, enforce_xue_blackout_c3: int,
    ):
        e, c = wp.tid()
        deltas[e, c] = 0.0
        crossings[e, c] = wp.uint8(0)
        if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0):
            return
        t = int(ep_step[e])
        if enforce_xue_blackout_c3 != 0:
            # Xue C3 / Eq. (18): verification disallowed inside blackout; require GCS-delivered evidence.
            ds = _fuse_uq88_v364(net, e, N_UAV, c, t, logmf, logme, eta, static_raw_count, zhang_max)
        else:
            # Pure-Zhang oracle ablation (explicit opt-out)
            p = float(0.0)
            n = float(0.0)
            for u in range(N_UAV):
                if net.ledger_gen[e, u, u, c] < 0:
                    continue
                if static_raw_count != 0:
                    plus = float(net.ledger_pos[e, u, u, c])
                    minus = float(net.ledger_neg[e, u, u, c])
                else:
                    age = wp.max(0.0, float(t - int(net.ledger_gen[e, u, u, c])))
                    w = wp.exp(-eta * age) * (1.0 / 256.0)
                    plus = float(net.ledger_pos[e, u, u, c]) * w
                    minus = float(net.ledger_neg[e, u, u, c]) * w
                if zhang_max != 0:
                    p = wp.max(p, plus)
                    n = wp.max(n, minus)
                else:
                    p += plus
                    n += minus
            ds = _ds_v79(p, n, logmf, logme)
        deltas[e, c] = prev_u[e, c] - ds[2]
        prev_u[e, c] = ds[2]
        is_target = (truth[e, c] != wp.uint8(0)) if require_truth != 0 else True
        currently_above = is_target and (ds[0] >= threshold)
        if currently_above and above[e, c] == wp.uint8(0):
            crossings[e, c] = wp.uint8(1)
        if once_per_cell != 0:
            if currently_above:
                above[e, c] = wp.uint8(1)
        else:
            above[e, c] = wp.uint8(1) if currently_above else wp.uint8(0)
```
**2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:399-405`** (`_reward_v79`, truyền `blackout_aoi_steps` và `enforce_blackout_c3: int`)
```python
            for u in range(N_UAV):
                if enforce_blackout_c3 != 0 and blackout_aoi_steps[e, u] > 0:
                    continue  # Xue C3: unsynchronized blackout observations earn no local credit
                if net.ledger_gen[e, u, u, cid] < 0:
                    continue
```

#### 5. Kiểm thử xác minh
- `test_d2_03_blackout_c3_blocks_in_zone_verification`: Đặt UAV 0 trong vùng mù ngay trên mục tiêu thật 5 bước (`m_local(F) >= 0.99`), xác nhận `v288_discoveries == 0` và `v288_discovery_bonus == 0.0`. Cho UAV 0 bay ra ngoài vùng mù và truyền về GCS; xác nhận thưởng chỉ kích hoạt sau khi GCS nhận đủ bằng chứng.

---

### D2-04 — `mission_v288.py` và `gcs_information_gain_v387.py` bỏ sót suy giảm `exp(-eta * age)` ở chế độ UQ8.8
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
Cả `_compute_zhang_reward_v288` và `update_gcs_info_v387` sao chép vòng lặp hợp nhất DS nội tuyến mà không truyền `ep_step` hay `ds_aoi_eta`, dẫn đến lệch hoàn toàn so với `_fuse_uq88_v364`, gây gai âm $r_1$ khi thăm lại ô và thưởng ngang nhau cho gói vùng mù cũ kỹ.

#### 2. Bằng chứng
- Chữ ký kernel tại `mission_v288.py:48-56` và `gcs_information_gain_v387.py:26-31` hoàn toàn thiếu `ep_step` và `eta`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đều xóa vòng lặp trùng lặp và gọi trực tiếp `_fuse_uq88_v364` từ `mission_v79_kernels.py` với đầy đủ `ep_step` và `ds_aoi_eta`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
- `mission_v288.py`: Đã khắc phục trọn vẹn trong bản vá `D2-03` ở trên.
- `scripts/gpu/gcs_information_gain_v387.py`: Gọi `_fuse_uq88_v364` trực tiếp (xem mã hợp nhất hoàn chỉnh cùng `D2-08`).

#### 5. Kiểm thử xác minh
- `test_d2_04_reward_obs_fusion_parity`: Xác minh `v288_prev_ignorance`, `gcs_min_u_v387` và `_fuse_uq88_v364(GCS)[2]` khớp trong sai số `1e-6` ở cả `static_raw_count=True/False`; gói cũ từ vùng mù (`psi=0.5`) nhận đúng một nửa `gcs_info_delta_v387` so với gói tươi (`0.40` vs `0.80`).

---

### D2-05 — Gán cứng `aoi_ewma=True` trong `WarpParallelMissionV79.__init__` làm chết nhánh MAC đơn điệu và khuếch đại 256×
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
`mission_v79.py:148` luôn truyền `aoi_ewma=True` vào `WarpCompressedRadioNetworkV67` bất kể `params.static_raw_count`, khiến nhánh hợp nhất Zhang MAX đơn điệu (`mac_delivery_v383.py:164-173`) trở thành mã chết và khiến `sense_batch_v67` (`inject_v67.py:54-67`) ghi giá trị nhân `256` vào thế giới đếm nguyên.

#### 2. Bằng chứng
- `mission_v79.py:148`: `aoi_ewma=True, aoi_eta=params.ds_aoi_eta`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đổi thành `aoi_ewma=(not params.static_raw_count)`. Hợp nhất thêm kiểm tra bất biến thời gian chạy của Fix A và gán `ledger_rx_age_s = 0.0` trong `inject_v67.py:68-73` của Fix B. **Lưu ý bắt buộc**: Phải triển khai đồng thời với `D2-12` mục 3 vì nhánh `mac_delivery_v383.py:164-173` sẽ chính thức hoạt động.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:143-152`**
```python
        self.network = WarpCompressedRadioNetworkV67(
            params.envs, num_uavs=6, grid_w=20, device=params.device, seed=params.seed,
            q_cap=params.queue_capacity, enable_peer=params.enable_peer,
            enable_data_mule=params.enable_data_mule,
            decentralized_peer_select=params.decentralized_peer_select,
            aoi_ewma=(not params.static_raw_count), aoi_eta=params.ds_aoi_eta,
            ...
        )
        if bool(self.network.dims.aoi_ewma) != (not params.static_raw_count):
            raise RuntimeError("Invariant violation: dims.aoi_ewma must equal (not params.static_raw_count)")
```
Và tại `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:68-73`, thêm `s.ledger_rx_age_s[e, u, u, cid] = wp.float16(0.0)` khi ghi tự cảm biến.

#### 5. Kiểm thử xác minh
- `test_d2_05_aoi_ewma_and_monotonic_mac`: Xác nhận `dims.aoi_ewma == 0` khi `static_raw_count=True`, gọi `sense_batch_v67` tăng `ledger_pos` thêm `1` (không phải `256`), và giao hai gói cùng `gen=5` là `(2,0)` rồi `(1,1)` cho kết quả hợp nhất `(2,1)`.

---

### D2-06 — Thổi phồng 256× ở UQ8.8 và farm thưởng không giới hạn do dao động EWMA / bay lơ lửng trong `gcs_max_gain_v364` / `peer_max_gain_v364`
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
`_deliver_data_v67` (`mac_delivery_v383.py:182-204`) cộng trực tiếp hiệu `uint16` thô vào `gcs_max_gain_v364`/`peer_max_gain_v364` mà không chia `256` ở UQ8.8, không có mực nước cao (high-watermark) đơn điệu chống dao động EWMA, và không có trần bão hòa theo ô (cho phép farm đến `65535`).

#### 2. Bằng chứng
- `mac_delivery_v383.py:197-204` và `train_one_hop_power_v365.py:390-393`.

#### 3. Đối chiếu Fix A vs Fix B
- **PARTIAL AGREEMENT — MERGED**:
  - **Fix A** thêm bộ đệm HWM đơn điệu `gcs_max_pos_hwm`, `gcs_max_neg_hwm` `(E, C)` `uint16` (chặn tuyệt đối dao động EWMA) với trần `4 * unit`, nhưng vẫn giữ tích lũy thô trong kernel và chỉ chia `256` ở `train_one_hop_power_v365.py` (rủi ro cho các caller khác đọc `gcs_max_gain_v364`).
  - **Fix B** chuẩn hóa `/ 256` ngay trong `mac_delivery_v383.py` (an toàn cho mọi caller), đặt trần `8 * unit` ($m(F) = 0.999997$ tại $m_f = 0.80$, đủ dư địa cho ô có nhiễu xung đột mà vẫn chặn farm), và fail-closed trong `train_one_hop_power_v365.py` khi `not network_information_gain_reward_v387 and not static_raw_count`.
  - **Hợp nhất tối ưu**: Kết hợp **HWM đơn điệu `gcs_max_pos_hwm`/`gcs_max_neg_hwm` của Fix A** + **chuẩn hóa tại nguồn `(gain_raw + 128) // 256`, trần `8 * unit` và fail-closed của Fix B**.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` & `reset_v67.py`**: Thêm `gcs_max_pos_hwm`, `gcs_max_neg_hwm` kiểu `(E, C)` `wp.uint16`, xóa về `0` khi reset.

**2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:182-204`** *(kết hợp `D2-12` mục 1)*
```python
                if new_info != 0:
                    if rx == dims.gcs_id:
                        wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                    else:
                        wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
                    if int(np_v) > old_pos or int(nn_v) > old_neg:
                        unit = 256 if dims.aoi_ewma != 0 else 1
                        sat = 8 * unit
                        cand_p = wp.min(sat, int(np_v))
                        cand_n = wp.min(sat, int(nn_v))
                        if rx == dims.gcs_id:
                            prev_pmax = int(s.gcs_max_pos_hwm[e, cid])
                            prev_nmax = int(s.gcs_max_neg_hwm[e, cid])
                            gain_p = wp.max(0, cand_p - prev_pmax)
                            gain_n = wp.max(0, cand_n - prev_nmax)
                            if gain_p > 0:
                                s.gcs_max_pos_hwm[e, cid] = wp.uint16(cand_p)
                            if gain_n > 0:
                                s.gcs_max_neg_hwm[e, cid] = wp.uint16(cand_n)
                        else:
                            prev_pmax = old_pos
                            prev_nmax = old_neg
                            for other in range(dims.n_uav):
                                if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
                                    prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
                                    prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
                            gain_p = wp.max(0, cand_p - wp.min(sat, prev_pmax))
                            gain_n = wp.max(0, cand_n - wp.min(sat, prev_nmax))
                        gain_raw = gain_p + gain_n
                        gain_counts = (gain_raw + 128) // 256 if dims.aoi_ewma != 0 else gain_raw
                        if gain_counts > 0:
                            if rx == dims.gcs_id:
                                wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
                            else:
                                wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
```
**3. `scripts/gpu/train_one_hop_power_v365.py:390-393`**:
```python
        if (not world.params.network_information_gain_reward_v387) and (not world.params.static_raw_count):
            raise ValueError("Legacy gcs_max_gain_v364 requires static_raw_count=True; enable network_information_gain_reward_v387 for UQ8.8 EWMA")
```

#### 5. Kiểm thử xác minh
- `test_d2_06_no_256x_inflation_and_hover_cap`: Giao 1 quan sát trong cả hai chế độ `static_raw_count=True/False`, xác nhận `gcs_max_gain_v364 == 1` (không phải `256`); bay lơ lửng 50 bước trên 1 ô, xác nhận tổng `gcs_max_gain_v364 <= 8`.

---

### D2-07 — Farm thưởng phát hiện do dao động (`once_per_cell=0`), trả thưởng báo động giả và trả thưởng trùng hai lần trong `mission_v288.py`
- **Mức độ**: `CRITICAL` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
(1) Mặc định `zhang_once_per_cell_v387 = False` (`mission_v80.py:27`) xóa `above[e, c] = 0` khi $m(F) < \tau$, cho phép farm `+10.0` vô hạn trên ô nhiễu; (2) không kiểm tra `truth[e, c]` nên trả `+10.0` cho báo động giả; (3) `WarpParallelMissionV288.__init__` không ép `params.r_tp == 0.0`, khiến cùng một mục tiêu nhận cả `r_tp = 25.0` và `OMEGA2_V288 = 10.0`.

#### 2. Bằng chứng
- Quỹ đạo DS tại $m_f=m_e=0.80$: `(2,0)->0.96 (+10)`, `(2,1)->0.8276 (reset)`, `(3,1)->0.9612 (+10)`, `(3,2)->0.8322 (reset)`, `(4,2)->0.9615 (+10)`.
- `mission_v288.py:144-147` chỉ kiểm tra `params.w_loc_team != 0.0`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đặt mặc định `zhang_once_per_cell_v387 = True`, thêm cờ `zhang_require_truth: bool = True`, và bổ sung `or params.r_tp != 0.0` trong `WarpParallelMissionV288.__init__`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:27`**
```python
    zhang_once_per_cell_v387: bool = True       # Chốt phát hiện 1 lần/ô/tập để chặn farm dao động
    zhang_require_truth_v395: bool = True       # Chặn trả thưởng +10.0 trên ô trống (false positive)
    enforce_xue_blackout_c3_v395: bool = True   # Thực thi Xue Constraint C3 (cấm xác minh trong vùng mù)
```
*(Xác thực `type(...) is bool` cho cả 3 cờ trong `GPUWorldV80Params.validate()`.)*

**2. `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:144-148`**
```python
    def __init__(self, params):
        if (not params.zhang_reward_no_shield or not params.zhang_force_action
                or params.exploration_reward_mode != 'ds_ignorance'
                or params.w_loc_team != 0.0 or params.r_tp != 0.0):
            raise ValueError('V288 locks no shield, Zhang force, and disables legacy w_loc_team=0 and r_tp=0 to prevent double-rewarding')
        super().__init__(params)
```

#### 5. Kiểm thử xác minh
- `test_d2_07_no_oscillation_fp_or_double_reward`: Chạy chuỗi `(2,0)->(2,1)->(3,1)->(3,2)->(4,2)` và xác nhận `v288_discoveries == 1`; kiểm tra ô trống `(truth==0)` trả `0.0`; kiểm tra `r_tp=25.0` ném `ValueError`.

---

### D2-08 — `gcs_information_gain_v387.py` gây crash lệch thiết bị CUDA, nghẽn đồng bộ `.numpy()`, hàm đọc có hiệu ứng phụ và thiếu chốt `done[e]`
- **Mức độ**: `HIGH` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P1`

#### 1. Nguyên nhân gốc
Dòng 69–70 gọi `.numpy()` (ép đồng bộ D2H mỗi bước) và trả tensor **CPU**, gây crash khi cộng với tensor `mission` trên **CUDA** tại `train_one_hop_power_v365.py:400`. Đồng thời, hàm sửa `gcs_min_u_v387` tại chỗ nên gọi lần 2 trong cùng bước trả `0.0`.

#### 2. Bằng chứng
- `gcs_information_gain_v387.py:69-70` và `train_one_hop_power_v365.py:382, 390, 400`.

#### 3. Đối chiếu Fix A vs Fix B
- **PARTIAL AGREEMENT — MERGED (Khắc phục nhược điểm của cả hai)**:
  - **Fix A** phát hiện điểm cực kỳ tinh tế: không được chặn `done[e] != 0` bên trong kernel vì ngay tại **bước cuối cùng hoàn thành nhiệm vụ** (`done[e]` vừa chuyển `0 -> 1` trong `step()`), `step_blocked[e]` vẫn là `0` và bước đó phải được nhận điểm `gcs_info_delta_v387`! Tuy nhiên, cơ chế idempotency `torch.equal(...)` ở Python của Fix A lại tạo một lần đồng bộ GPU->CPU mỗi bước.
  - **Fix B** dùng bộ đệm `gcs_info_last_step_v387` trên GPU + kernel đánh dấu `(E,)` riêng biệt (0 đồng bộ D2H, 0 race condition), nhưng lại chặn `done[e] != 0` (làm mất điểm bước cuối) và thiếu kiểm tra `episode_id` khi reset bất đồng bộ theo từng env.
  - **Hợp nhất tối ưu**: Dùng **cặp bộ đệm GPU `(gcs_info_last_ep_v387, gcs_info_last_step_v387)` + kernel đánh dấu `(E,)` của Fix B** (0 D2H sync, an toàn với reset bất đồng bộ) + **giữ `step_blocked[e]` thay vì `done[e]` để bảo toàn điểm bước cuối của Fix A** + **tổng tích lũy FP64 trên thiết bị `.sum(dim=1, dtype=torch.float64).to(dtype=torch.float32)` của Fix A**.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `scripts/gpu/one_hop_world_v365.py:149-152`** (cấp phát thêm 2 mảng `(E,)` `int32` khởi tạo `-1`, xóa về `-1` trong `reset_gcs_info_v387`):
```python
        if params.network_information_gain_reward_v387:
            self.buffers['gcs_min_u_v387'] = wp.full((self.envs, int(self.network.dims.num_cells)), 1.0, dtype=wp.float32, device=self.device)
            self.buffers['gcs_info_delta_v387'] = wp.zeros((self.envs, int(self.network.dims.num_cells)), dtype=wp.float32, device=self.device)
            self.buffers['gcs_info_last_ep_v387'] = wp.full((self.envs,), -1, dtype=wp.int32, device=self.device)
            self.buffers['gcs_info_last_step_v387'] = wp.full((self.envs,), -1, dtype=wp.int32, device=self.device)
```
**2. `scripts/gpu/gcs_information_gain_v387.py:26-71`** *(tích hợp `D2-04` và `D2-08`)*
```python
from zhang_xue.gpu.kernels.mission_v79_kernels import _fuse_uq88_v364

@wp.kernel
def update_gcs_info_v387(
    s: NetworkBuffersV67, d: SimDimsV67,
    ep_id: wp.array(dtype=wp.int32), ep_step: wp.array(dtype=wp.int32),
    last_ep: wp.array(dtype=wp.int32), last_step: wp.array(dtype=wp.int32),
    minimum: wp.array2d(dtype=wp.float32), delta: wp.array2d(dtype=wp.float32),
    logmf: wp.float64, logme: wp.float64, eta: float, raw_count: int, zhang_max: int,
    failed: wp.array(dtype=wp.uint8), blocked: wp.array(dtype=wp.uint8),
    post_blocked: wp.array(dtype=wp.uint8),
):
    e, c = wp.tid()
    if last_ep[e] == ep_id[e] and last_step[e] == ep_step[e]:
        return  # Idempotent: keep cached delta[e, c] for repeated reads on same step
    delta[e, c] = 0.0
    if failed[e] != wp.uint8(0) or blocked[e] != wp.uint8(0) or post_blocked[e] != wp.uint8(0) or s.overflow[e] != wp.uint8(0):
        return
    u = _fuse_uq88_v364(s, e, d.gcs_id, c, int(ep_step[e]), logmf, logme, eta, raw_count, zhang_max)[2]
    was = minimum[e, c]
    now = wp.min(was, u)
    delta[e, c] = wp.max(0.0, was - now)
    minimum[e, c] = now

@wp.kernel
def _mark_gcs_info_step_v387(
    ep_id: wp.array(dtype=wp.int32), ep_step: wp.array(dtype=wp.int32),
    last_ep: wp.array(dtype=wp.int32), last_step: wp.array(dtype=wp.int32),
):
    e = wp.tid()
    last_ep[e] = ep_id[e]
    last_step[e] = ep_step[e]

def gcs_information_gain_v387(world) -> torch.Tensor:
    if not world.params.network_information_gain_reward_v387:
        raise ValueError('GCS information shaping is disabled in this ablation')
    b = world.buffers
    cells = int(world.network.dims.num_cells)
    if any(b[k].shape != (world.envs, cells) for k in ('gcs_min_u_v387', 'gcs_info_delta_v387')):
        raise ValueError('GCS information buffers must match the network grid')
    if 'gcs_info_last_ep_v387' not in b:
        b['gcs_info_last_ep_v387'] = wp.full((world.envs,), -1, dtype=wp.int32, device=world.device)
        b['gcs_info_last_step_v387'] = wp.full((world.envs,), -1, dtype=wp.int32, device=world.device)
    world._launch(update_gcs_info_v387, (world.envs, cells), [
        world.network.state, world.network.dims,
        b['episode_id'], b['episode_step'], b['gcs_info_last_ep_v387'], b['gcs_info_last_step_v387'],
        b['gcs_min_u_v387'], b['gcs_info_delta_v387'],
        float(world.logmf), float(world.logme), float(world.params.ds_aoi_eta),
        int(world.params.static_raw_count), int(world.params.zhang_max_fusion_v364),
        b['failed'], b['step_blocked'], b['post_step_blocked'],
    ])
    world._launch(_mark_gcs_info_step_v387, world.envs, [
        b['episode_id'], b['episode_step'], b['gcs_info_last_ep_v387'], b['gcs_info_last_step_v387'],
    ])
    return wp.to_torch(b['gcs_info_delta_v387']).sum(dim=1, dtype=torch.float64).to(dtype=torch.float32)
```

#### 5. Kiểm thử xác minh
- `test_d2_08_cuda_idempotent_and_terminal_step`: Chạy trên CPU & CUDA, kiểm tra `out.device == mission.device`, gọi 2 lần liên tiếp trong cùng bước cho kết quả bằng nhau (`> 0`), bước hoàn thành cuối (`done=1, step_blocked=0`) vẫn nhận thưởng, và bước sau đó (`step_blocked=1`) trả `0.0`.

---

### D2-09 — Ghi đè âm thầm bộ đệm scratch dùng lại trong `zhang_local_ds_v280.py` và `zhang_eq26_footprint_v287.py`
- **Mức độ**: `HIGH` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P1`

#### 1. Nguyên nhân gốc
`wp.to_torch(buf).to(device=learner_device, dtype=torch.float32)` không có `copy=True` sẽ trả về **view trỏ thẳng vào cùng vùng nhớ scratch** khi thiết bị và kiểu dữ liệu trùng nhau; bước `t+1` ghi đè âm thầm `obs_t` trước khi đưa vào replay buffer.

#### 2. Bằng chứng
- `zhang_local_ds_v280.py:70` và `zhang_eq26_footprint_v287.py:99`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai thêm `copy=True` vào lời gọi `.to(...)`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:70
    return wp.to_torch(buf).to(device=learner_device, dtype=torch.float32, copy=True)

# research/zhang_xue/src/zhang_xue/gpu/zhang_eq26_footprint_v287.py:99
    return wp.to_torch(cache).to(device=learner_device, dtype=torch.float32, copy=True)
```

#### 5. Kiểm thử xác minh
- `test_d2_09_no_scratch_aliasing`: Lưu `obs0` và bản sao `snap0 = obs0.clone()` trên cùng thiết bị (CPU-CPU và CUDA-CUDA), chạy 1 bước làm thay đổi DS, gọi `obs1`, xác nhận `torch.equal(obs0, snap0)` và `obs0.data_ptr() != obs1.data_ptr()`.

---

### D2-10 — Thiếu bộ đếm AoI vùng mù theo từng UAV $\theta_t^k$ (Xue Eq. 8, 15, 20) & chưa che TX trong vùng mù ở `WarpParallelMissionV79`
- **Mức độ**: `HIGH` | **Trạng thái**: `CONSENSUS_CONFIRMED` ($\theta_t^k$) + `ADJUDICATOR_CONFIRMED` (V79 TX) | **Đợt**: `P1`

#### 1. Nguyên nhân gốc
(1) Toàn bộ Warp world chỉ có cờ nhị phân tức thời `own_radio` mà không có bộ đếm lưu trú liên tiếp trong vùng mù $\theta_t^k$ (Xue Eq. 8), giá trị chuẩn hóa $\min(1, \theta_t^k / \theta_f)$ (Eq. 20) hay phạt độ tươi $r_t^\theta$ (Eq. 15). (2) `WarpParallelMissionV79.step():401` gọi `resolve_compact3_v67` không truyền `w["mask"]`, cho phép UAV phát gói DATA ngay trong vùng mù và khóa slot `pending_valid`.

#### 2. Bằng chứng
- `mission_v79_reset_obs.py:203-210`, `mission_v79.py:401`, `inject_v67.py:186-218`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)** về thuật toán và sửa TX mask `resolve_compact3_v67_unfailed`.
- **Chọn cấu trúc mô-đun của Fix B**: Tách kernel sang tệp mới `blackout_aoi_v395.py` (~46 LOC) thay vì nhét vào `mission_v79_kernels.py` (đã 499 LOC), đồng thời giữ guard `failed[e] != 0` và xóa bộ đếm về `0` khi `battery[e, u] <= 0.0`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. Tệp mới `research/zhang_xue/src/zhang_xue/gpu/kernels/blackout_aoi_v395.py`**
```python
"""Xue et al. (2026) Eq. (8)/(15)/(20) per-UAV blackout dwell AoI counter."""
from __future__ import annotations

from zhang_xue.gpu.kernels.mission_v79_kernels import GRID
from zhang_xue.gpu.kernels.phy_v67 import _in_blackout_v67
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.kernel
    def update_blackout_aoi_v395(
        pos: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32),
        n_bo: int, blackout_r: int, bo_stride: int, blackout_shape_id: int,
        blocked: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        theta_steps: wp.array2d(dtype=wp.int32),
        staleness_norm: wp.array2d(dtype=wp.float32),
        theta_f: float,
    ):
        e, u = wp.tid()
        if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0):
            return
        if battery[e, u] <= 0.0:
            theta_steps[e, u] = 0
            staleness_norm[e, u] = 0.0
            return
        in_bo = _in_blackout_v67(
            pos[e, u, 0], pos[e, u, 1], GRID, 50.0,
            blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id,
        )
        cur = theta_steps[e, u] + 1 if in_bo != 0 else 0
        theta_steps[e, u] = cur
        staleness_norm[e, u] = wp.min(1.0, float(cur) / wp.max(1.0e-6, theta_f))

    @wp.kernel
    def reset_blackout_aoi_v395(
        done: wp.array(dtype=wp.uint8),
        theta_steps: wp.array2d(dtype=wp.int32),
        staleness_norm: wp.array2d(dtype=wp.float32),
    ):
        e, u = wp.tid()
        if done[e] != wp.uint8(0):
            theta_steps[e, u] = 0
            staleness_norm[e, u] = 0.0
```
**2. `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:101, 200-209, 392, 401`**:
- Thêm tham số `blackout_theta_f_s: float = 30.0` (`> 0.0`) và `w_blackout_aoi_v395: float = 0.0` (`>= 0.0`, phạt Xue Eq. 15 tùy chọn vào `reward[e]` và `components[e, 7]`).
- Cấp phát `"blackout_aoi_steps": ((params.envs, 6), wp.int32)` và `"blackout_staleness_norm": ((params.envs, 6), wp.float32)` trong `self.buffers`, gọi `reset_blackout_aoi_v395` khi reset và `update_blackout_aoi_v395` ngay sau bước di chuyển ở cả `mission_v79.py` và `mission_v80.py`.
- Sửa `mission_v79.py:392, 401`:
```python
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67, resolve_compact3_v67_unfailed, inject_v67
        ...
        self._launch(resolve_compact3_v67_unfailed, (self.envs, 6), [
            n.state, n.dims, discrete, w["pos_xy"], n._dest_buf, w["failed"], w["mask"],
        ])
```

#### 5. Kiểm thử xác minh
- `test_d2_10_theta_counter_and_v79_tx_mask`: Giữ UAV 0 trong vùng mù 5 bước -> `blackout_aoi_steps[0, 0] == 5`, `blackout_staleness_norm == 5/30`, và 0 gói DATA được bơm trên V79; thoát vùng mù ở bước 6 -> đặt lại về `0`.

---

### D2-11 — Suy giảm sau tải lên trong `_reward_v79` làm rớt `tp_active` trong khi `tp` vẫn chốt, gây lệch `mission_success` so với phần thưởng
- **Mức độ**: `HIGH` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P1`

#### 1. Nguyên nhân gốc
Do `_fuse_uq88_v364` suy giảm liên tục, khi $m(F)$ tụt dưới `confirm`, `_reward_v79:444-446` xóa `tp_active[e, cid] = 0` dù `tp[e, cid]` vẫn là `1` (`r_tp` đã trả), khiến `mission_success = (confirmed >= num_targets)` thất bại dù đã xác minh 100% mục tiêu.

#### 2. Bằng chứng
- `mission_v79_kernels.py:443-462`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai không cho phép thu hồi trạng thái xác minh mục tiêu thật (phù hợp Zhang Eq. 18 & Xue Eq. 12). Chọn cách làm gọn của **Fix B**: không bao giờ xóa `tp_active[e, cid]` một khi đã xác minh, để `tp_active == tp` luôn đồng bộ 1-1.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:443-448`**
```python
# BEFORE:
            else:
                if truth[e, cid] != wp.uint8(0) and tp_active[e, cid] == wp.uint8(1):
                    tp_active[e, cid] = wp.uint8(0)
                    tp_drops[e] = tp_drops[e] + 1
                elif enable_fp_unlatch != 0 and truth[e, cid] == wp.uint8(0) and fp[e, cid] == wp.uint8(1):
                    fp[e, cid] = wp.uint8(0)

# AFTER:
            else:
                # Zhang Eq. (18) & Xue Eq. (12): verified targets remain permanently cleared.
                if enable_fp_unlatch != 0 and truth[e, cid] == wp.uint8(0) and fp[e, cid] == wp.uint8(1):
                    fp[e, cid] = wp.uint8(0)
```

#### 5. Kiểm thử xác minh
- `test_d2_11_verified_targets_stay_confirmed`: Xác minh đủ `num_targets` tại GCS, chạy thêm 200 bước với `ds_aoi_eta=0.02` ở cả `static_raw_count=True/False`; xác nhận `tp_active == tp` và `mission_success` luôn đúng.

---

### D2-12 — `mac_delivery_v383.py` bỏ sót quan sát EWMA mới, cho phép gói vùng mù cũ ăn thưởng AoI trễ bằng 0 & lệch timestamp ở chế độ không EWMA
- **Mức độ**: `HIGH` | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt**: `P1` *(mục 3 triển khai cùng P0 `D2-05`)*

#### 1. Nguyên nhân gốc
(1) Dòng 182 lọc `gcs_novel_evidence_v362` theo `np_v > old_pos or nn_v > old_neg`, làm rơi quan sát mới sau suy giảm EWMA; (2) dòng 205–212 chỉ cập nhật `gcs_latest`/`gcs_last_rx_us` khi `gen > latest`, khiến gói vùng mù cũ (`gen=1` đến ở `t=50s`) kích hoạt xác nhận sau gói `gen=2` (`t=2.002s`) được tính `delay = 0.002s`; (3) dòng 164–173 (nhánh không EWMA) cập nhật `ledger_gen`/`ledger_rx_age_s` ngay cả khi `new_info == 0`.

#### 2. Bằng chứng
- `mac_delivery_v383.py:164-212` và `mission_v79_kernels.py:434-437`.

#### 3. Đối chiếu Fix A vs Fix B
- **PARTIAL AGREEMENT — MERGED**:
  - **Mục 1 (dòng 182)**: Cả hai đồng thuận bỏ điều kiện `np_v > old_pos or nn_v > old_neg` khỏi nhánh đếm `novel_evidence`.
  - **Mục 3 (dòng 164–173)**: Cả hai đồng thuận chỉ cập nhật `ledger_gen`/`ledger_rx_age_s` khi `new_info != 0`; chọn thêm `or old_g < 0` của **Fix B** để xử lý chính xác gói đầu tiên có `gen == 0`.
  - **Mục 2 (dòng 205–212 — AoI xác nhận trễ)**: **Fix A vượt trội hơn Fix B**. Fix B ghi đè trực tiếp `s.gcs_latest[e, cid]` lùi về `gen=1`, làm sai lệch AoI liên tục của ô (`_reward_v79:453-454`). Fix A thêm cặp bộ đệm chuyên biệt `gcs_trigger_gen` (`int16`, khởi tạo `-1`) và `gcs_trigger_rx_us` (`int32`, khởi tạo `-1`) chỉ ~2.4 KB/env, vừa giữ `gcs_latest` đơn điệu cho AoI ô vừa tính đúng độ trễ thực của gói kích hoạt xác nhận.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `state_v67.py` & `reset_v67.py`**: Thêm `gcs_trigger_gen` `(E, C)` `wp.int16` (reset về `-1`) và `gcs_trigger_rx_us` `(E, C)` `wp.int32` (reset về `-1`).

**2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:164-174, 205-212`**
```python
# Lines 164-174 (non-EWMA branch):
                else:
                    if np_v > s.ledger_pos[e, rx, org, cid] or nn_v > s.ledger_neg[e, rx, org, cid]:
                        new_info = 1
                        if np_v > s.ledger_pos[e, rx, org, cid]:
                            s.ledger_pos[e, rx, org, cid] = np_v
                        if nn_v > s.ledger_neg[e, rx, org, cid]:
                            s.ledger_neg[e, rx, org, cid] = nn_v
                        if gen > old_g or old_g < 0:
                            s.ledger_gen[e, rx, org, cid] = wp.int16(gen)
                            s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
```
```python
# Lines 205-212 (GCS delivery timestamps):
                if rx == dims.gcs_id:
                    if new_info != 0:
                        s.gcs_trigger_gen[e, cid] = wp.int16(gen)
                        s.gcs_trigger_rx_us[e, cid] = s.now[e]
                    latest = int(s.gcs_latest[e, cid])
                    if gen > latest or (gen == latest and new_info != 0):
                        s.gcs_latest[e, cid] = wp.int16(gen)
                        s.gcs_last_rx_us[e, cid] = s.now[e]
```
**3. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:434-437`**
```python
                        trig_rx = net.gcs_trigger_rx_us[e, cid]
                        trig_gen = int(net.gcs_trigger_gen[e, cid])
                        rx_t = float(trig_rx - net.mission_epoch_us[e]) / 1.0e6 if trig_rx >= 0 else float(t)
                        gen_t = float(trig_gen) if trig_gen >= 0 else float(net.gcs_latest[e, cid])
                        delay = wp.max(0.0, rx_t - gen_t)
                        delivered += r_tp + w_aoi * wp.exp(-delay / ref_age)
```

#### 5. Kiểm thử xác minh
- `test_d2_12_stale_confirming_upload_and_non_ewma_sync`: Giao `(pos=1, gen=2)` tại `t=2.002s`, rồi giao `(pos=1, gen=1)` tại `t=50.0s` đẩy `m(F) >= 0.95`; xác nhận `delay ≈ 49.0s` đồng thời `gcs_latest` vẫn giữ `2`. Kiểm tra ở `aoi_ewma=0`, gói `(2,0,gen=10)` sau `(2,0,gen=5)` không đẩy `ledger_gen`.

---

### D2-13 — `dempster_shafer.py` bỏ qua sentinel (`gen_ts_s < 0`), thiếu kiểm tra `eta`, chiết khấu trẻ hóa, rò rỉ khối lượng âm & xác nhận bằng 1 báo động giả
- **Mức độ**: `MEDIUM` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P2`

#### 1. Nguyên nhân gốc
(1) `fuse_provenance_counts` không bỏ qua `gen_ts_s < 0` ở chế độ `zhang_max`/`eta==0` và bỏ qua `eta > 0` trong `zhang_max`; (2) `fuse_ewma_provenance_uq88` và `fuse_raw_provenance_counts` thiếu kiểm tra `eta >= 0`, `isfinite` và độ dài mảng khớp nhau; (3) `combine_ds_masses` không kẹp giá trị âm nhỏ `>= -1e-12` về `0.0`; (4) `decode_uq88` không kiểm tra miền `[0, 65535]` và `bool`; (5) `sensor_likelihood_to_bba` mặc định `max_mass=None` cho `m_f = 0.9647 >= 0.95` (1 báo động giả đủ xác nhận mục tiêu).

#### 2. Bằng chứng
- `dempster_shafer.py:183, 220-230, 233-254, 279-292, 311-312, 342-358`; `observations.py:18, 33`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai sửa toàn bộ 5 nhóm lỗi giống hệt nhau và đồng bộ `observations.py`. Chọn `_xue_discounted_count_py` của **Fix B** để khớp 1-1 với `_xue_discounted_count_v395` của Warp, cộng thêm kẹp `[0.0, 1.0]` của Fix A trong `combine_ds_masses`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py`**
```python
def _xue_discounted_count_py(raw_cnt: int, rx_age_s: float, eta: float, m_single: float) -> float:
    if raw_cnt <= 0:
        return 0.0
    if eta <= 0.0 or rx_age_s <= 0.0 or m_single >= 1.0:
        return float(raw_cnt)
    lm = math.log1p(-m_single)
    eta_age = eta * rx_age_s
    psi = math.exp(-eta_age)
    x = raw_cnt * lm
    disc_m = psi * (-math.expm1(x))
    if disc_m <= 0.5:
        return math.log1p(-disc_m) / lm
    one_minus_disc = (-math.expm1(-eta_age)) + psi * math.exp(x)
    return math.log(max(1e-300, one_minus_disc)) / lm
```
- `fuse_raw_provenance_counts:183`: `if not (len(n_pos) == len(n_neg) == len(gen_ts_s)): raise ValueError("origin arrays must match")`
- `combine_ds_masses:220-222`: Sau khi kiểm tra sai số `[-1e-12, 1+1e-12]`, kẹp `at, af, au = (min(1.0, max(0.0, float(v))) for v in (at, af, au))` (tương tự cho `b`).
- `sensor_likelihood_to_bba:234`: Đổi mặc định `max_mass: float | None = 0.80`.
- `fuse_provenance_counts:279-292`: Lọc `if t < 0 or (pos == 0 and neg == 0): continue`, kiểm tra `math.isfinite(delay) and delay >= 0.0` khi `eta > 0`, dùng `_xue_discounted_count_py` cho `mode == "zhang_max"` khi `eta > 0`.
- `decode_uq88:311-312`: Từ chối `bool`, không phải số nguyên, hoặc ngoài `[0, 65535]`.
- `fuse_ewma_provenance_uq88:342-346`: Kiểm tra `math.isfinite(eta) and eta >= 0.0`, `math.isfinite(float(now_s))`, và `len(q_pos) == len(q_neg) == len(gen_ts_s)`.
- `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33`: Truyền `eta=self.cfg.ds_aoi_eta` cho cả hai chế độ `sum` và `zhang_max`.

#### 5. Kiểm thử xác minh
- `test_d2_13_cpu_ds_validation_and_warp_parity`: Kiểm tra bỏ qua `gen_ts_s=-1`, từ chối `eta < 0` / `decode_uq88(-1)` / `decode_uq88(True)`, `sensor_likelihood_to_bba(0.85, 0.03) == (0.80, 0.80)`, và đối chiếu CPU vs Warp trong sai số `1e-5`.

---

### D2-14 — `v149_ds_reference.py` kẹp độc lập `n_eff_cap=25` phá vỡ Zhang Eq. (17), tràn dưới FP64 và lan truyền `NaN` âm thầm
- **Mức độ**: `MEDIUM` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P2`

#### 1. Nguyên nhân gốc
(1) Kẹp độc lập `pos`, `neg` về `25` biến `(30, 25)` ($m(F) = 0.999680$) thành `(25, 25)` ($m(F) = 0.500000$); (2) `np.exp` không dịch log tràn dưới về `0.0` với tùy chọn hợp lệ (`r_pos=1-1e-7, cap=50`); (3) `NaN` vượt qua `np.any(den <= 0)`.

#### 2. Bằng chứng
- `v149_ds_reference.py:20-39`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đặt `n_eff_cap: int | None = None`, dịch log `shift = np.maximum(a, b)` và kiểm tra `np.isfinite`. Chọn **Fix B** vì khi người dùng chủ động đặt `n_eff_cap`, Fix B thu phóng tỉ lệ (`scale = n_eff_cap / peak`) giữ nguyên tỷ số `p/n` thay vì kẹp độc lập, đồng thời từ chối số đếm âm.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py:9-40`**
```python
@dataclass(frozen=True)
class StableDSOptions:
    r_pos: float = 0.8
    r_neg: float = 0.8
    n_eff_cap: int | None = None
    yager_threshold: float | None = None

    def __post_init__(self):
        if not (0.0 < self.r_pos < 1.0 and 0.0 < self.r_neg < 1.0):
            raise ValueError('mass parameters must lie in (0, 1)')
        if self.n_eff_cap is not None and not (type(self.n_eff_cap) is int and 1 <= self.n_eff_cap <= 65535):
            raise ValueError('count cap must be None or int in [1, 65535]')
        if self.yager_threshold is not None and not (0.0 < self.yager_threshold < 1.0):
            raise ValueError('Yager threshold must lie in (0, 1)')

def ds_counts_stable(pos_count, neg_count, *, cfg: StableDSOptions = StableDSOptions()):
    p, n = np.broadcast_arrays(np.asarray(pos_count, dtype=np.float64), np.asarray(neg_count, dtype=np.float64))
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        raise ValueError('counts must be finite (no NaN/Inf)')
    if np.any(p < 0.0) or np.any(n < 0.0):
        raise ValueError('counts must be non-negative')
    if cfg.n_eff_cap is not None:
        peak = np.maximum(p, n)
        scale = np.where(peak > cfg.n_eff_cap, cfg.n_eff_cap / np.maximum(peak, 1.0), 1.0)
        p, n = p * scale, n * scale
    a = p * np.log1p(-cfg.r_pos)
    b = n * np.log1p(-cfg.r_neg)
    shift = np.maximum(a, b)
    pa, pb, pu = np.exp(a - shift), np.exp(b - shift), np.exp(np.minimum(a, b))
    fp, en = -np.expm1(a), -np.expm1(b)
    K = fp * en
    mf_num, me_num = pb * fp, pa * en
    den = mf_num + me_num + pu
    if not np.all(np.isfinite(den)) or np.any(den <= 0.0):
        raise FloatingPointError('unrepresentable DS denominator')
    yager = (np.zeros_like(K, dtype=bool) if cfg.yager_threshold is None else K > cfg.yager_threshold)
    un_raw, up_raw = np.exp(b), np.exp(a)
    mf = np.where(yager, fp * un_raw, mf_num / den)
    me = np.where(yager, en * up_raw, me_num / den)
    mu = np.where(yager, up_raw * un_raw + K, pu / den)
    stack = np.stack((mf, me, mu), axis=-1).astype(np.float32)
    d = np.sum(stack, axis=-1, keepdims=True, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise FloatingPointError('mass underflow')
    stack = (stack / d).astype(np.float32)
    return stack[..., 0], stack[..., 1], stack[..., 2], K.astype(np.float32), yager
```

#### 5. Kiểm thử xác minh
- `test_d2_14_v149_reference`: Xác nhận `(30, 25)` cho `m(F) == 0.999680 ± 1e-5`; `StableDSOptions(r_pos=1-1e-7, r_neg=1-1e-7, n_eff_cap=50)` không ném `FloatingPointError`; `np.nan` và `-1.0` ném `ValueError`.

---

### D2-15 — Giá trị mặc định `confirm_th=0.90` & `ds_uncertainty_ceiling=0.20` lệch khỏi Zhang (2024) Table II ($\tau=0.95$, không trần)
- **Mức độ**: `MEDIUM` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P2`

#### 1. Nguyên nhân gốc
`GPUWorldV79Params` và `DSCorrelationMitigator.is_confirmed` đặt mặc định `confirm_th = 0.90` và `ds_uncertainty_ceiling = 0.20` (từ Xue Eq. 11, ngoài phạm vi blackout-only), lệch với Zhang (2024) Table II ($\tau = 0.95$, không trần bất định).

#### 2. Bằng chứng
- `mission_v79.py:88-89` và `ds_correlation_mitigation.py:142-143`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đổi mặc định sang `confirm_th = 0.95` và `ds_uncertainty_ceiling = 1.0` (các YAML đóng băng có khai báo tường minh vẫn giữ nguyên giá trị YAML).

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
```python
# mission_v79.py:88-89
    confirm_th: float = 0.95              # Zhang (2024) Table II tau = 0.95
    ds_uncertainty_ceiling: float = 1.0   # 1.0 disables Xue Eq. (11) ceiling

# ds_correlation_mitigation.py:142-143
        confirm_th: float = 0.95,
        uncertainty_ceiling: float = 1.0,
```

#### 5. Kiểm thử xác minh
- `test_d2_15_zhang_table2_defaults`: Xác nhận `GPUWorldV79Params().confirm_th == 0.95` và `ds_uncertainty_ceiling == 1.0`.

---

### D2-16 — `_ds_v79` thiếu chốt đầu vào âm/`NaN`, triệt tiêu FP32 khi `mf != me` & bước nhảy `1e-7` tại `_deng_norm_v79`
- **Mức độ**: `MEDIUM` | **Trạng thái**: `CONSENSUS_CONFIRMED` (guards) + `ADJUDICATOR_CONFIRMED` (triệt tiêu & Deng) | **Đợt**: `P0`

#### 1. Nguyên nhân gốc
(1) `if p + n <= 0.0:` để lọt `NaN` và cặp trái dấu `(5, -2)`; (2) nhánh bất đối xứng `mf != me` tính `a - shift` ở FP32 gây triệt tiêu thảm khốc (sai số `2.43e-4` tại `(10000, 13684)`); (3) `_deng_norm_v79` cắt ngưỡng ở `1e-7` tạo bước nhảy `1.72e-6`.

#### 2. Bằng chứng
- `mission_v79_ds.py:15-61`; kiểm chứng Python sai số `2.43e-4` và `1.09e-4`.

#### 3. Đối chiếu Fix A vs Fix B
- **PARTIAL AGREEMENT — MERGED**:
  - Cả hai hạ ngưỡng `_deng_norm_v79` xuống `1.0e-30` và dùng `not (p >= 0.0)` để bắt cả âm lẫn `NaN`.
  - **Khác biệt ở nhánh bất đối xứng**: Fix A dùng Dekker `_two_prod_diff_f32` (20 dòng, vẫn chịu sai số làm tròn FP32 của bản thân tham số đầu vào `logmf`/`logme`). **Fix B dùng `logmf: wp.float64, logme: wp.float64`** (mọi caller Python đã truyền `float(world.logmf)` 64-bit) với 3 phép toán vô hướng `wp.float64`, khử cả sai số cắt cụt đầu vào lẫn triệt tiêu `a - b` xuống `< 1e-7` trên cả CPU lẫn CUDA/T4!
  - **Hợp nhất**: Chọn **phép tính `wp.float64` vô hướng của Fix B** + **guard đầy đủ `not (logmf <= 0.0) or not (logme <= 0.0)` của Fix A**.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py:15-62`**
```python
    @wp.func
    def _deng_norm_v79(mt: float, mf: float, mu: float) -> float:
        h = float(0.0)
        if mt > 1.0e-30:
            h -= mt * wp.log(mt)
        if mf > 1.0e-30:
            h -= mf * wp.log(mf)
        if mu > 1.0e-30:
            h -= mu * wp.log(mu / 3.0)
        return wp.max(0.0, h / 1.6094379124341003)

    @wp.func
    def _ds_v79(p: float, n: float, logmf: wp.float64, logme: wp.float64) -> wp.vec3:
        if (not (p >= 0.0) or not (n >= 0.0)
                or not (logmf <= wp.float64(0.0)) or not (logme <= wp.float64(0.0))
                or (p + n <= 0.0)):
            return wp.vec3(0.0, 0.0, 1.0)
        certain_true = p > 0.0 and logmf < wp.float64(-1.0e30)
        certain_false = n > 0.0 and logme < wp.float64(-1.0e30)
        if certain_true and certain_false:
            return wp.vec3(0.0, 0.0, 1.0)
        if certain_true:
            return wp.vec3(1.0, 0.0, 0.0)
        if certain_false:
            return wp.vec3(0.0, 1.0, 0.0)
        a64 = wp.float64(p) * logmf if p > 0.0 else wp.float64(0.0)
        b64 = wp.float64(n) * logme if n > 0.0 else wp.float64(0.0)
        a = wp.float32(a64)
        b = wp.float32(b64)
        if a64 >= b64:
            pa = float(1.0)
            pb = wp.exp(wp.float32(b64 - a64))
            pu = wp.exp(wp.max(-80.0, b))
        else:
            pa = wp.exp(wp.float32(a64 - b64))
            pb = float(1.0)
            pu = wp.exp(wp.max(-80.0, a))
        mt = pb * _neg_expm1_v79(a) if p > 0.0 else 0.0
        me = pa * _neg_expm1_v79(b) if n > 0.0 else 0.0
        norm = wp.max(1.0e-20, mt + me + pu)
        return wp.vec3(mt / norm, me / norm, pu / norm)
```
*(Cập nhật chú thích kiểu `logmf: wp.float64, logme: wp.float64` trên các kernel Warp truyền `logmf/logme`; không cần sửa lệnh gọi phía Python.)*

#### 5. Kiểm thử xác minh
- `test_d2_16_ds_guards_and_asymmetric_fp32`: Kiểm tra `(NaN, 1.0)` và `(5.0, -2.0)` trả `(0, 0, 1)`; kiểm tra `(10000, 13684, 0.85, 0.75)` và `(65535, 65535, 0.8, 0.800001)` có sai số `< 1e-6` so với FP64 trên cả CPU và CUDA; kiểm tra liên tục `_deng_norm_v79` qua `1e-7`.

---

### D2-17 — `ds_correlation_mitigation.py` gán cứng hợp nhất SUM, đóng băng `indep_pos_hits` khi bay lơ lửng & không bao giờ xóa `uav_pos_mask`
- **Mức độ**: `MEDIUM` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P2`

#### 1. Nguyên nhân gốc
`fused_cell` gán cứng `.sum()`; `record()` cập nhật `last_obs_step` mỗi bước khiến `dt >= cooldown_s` không bao giờ đúng lại khi bay lơ lửng (`indep_pos_hits` kẹt ở `1`); và `uav_pos_mask` chỉ OR bit mà không bao giờ xóa bit khi có quan sát âm bác bỏ.

#### 2. Bằng chứng
- `ds_correlation_mitigation.py:108-151`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai đều thêm `fusion_mode: str = "zhang_max"`, theo dõi riêng `last_indep_pos_step`, và cập nhật động bit `u` của `uav_pos_mask` theo `eff_pos[u, c] > eff_neg[u, c]`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:60-136`**
- Trong `__init__`: thêm `fusion_mode: str = "zhang_max"` (kiểm tra trong `("zhang_max", "sum")`) và `self.last_indep_pos_step = np.full((self.num_uavs, self.num_cells), -1, dtype=np.int16)`.
- Trong `record()` và `fused_cell()`:
```python
        if det:
            self.eff_pos[u, c] = np.float32(float(self.eff_pos[u, c]) + w)
            prev_indep = int(self.last_indep_pos_step[u, c])
            if prev_indep < 0 or (t - prev_indep) >= self.cooldown_s:
                self.indep_pos_hits[c] = np.uint16(min(65535, int(self.indep_pos_hits[c]) + 1))
                self.last_indep_pos_step[u, c] = np.int16(min(32767, t))
        else:
            self.eff_neg[u, c] = np.float32(float(self.eff_neg[u, c]) + w)
        if float(self.eff_pos[u, c]) > float(self.eff_neg[u, c]):
            self.uav_pos_mask[c] = np.uint8(int(self.uav_pos_mask[c]) | (1 << u))
        else:
            self.uav_pos_mask[c] = np.uint8(int(self.uav_pos_mask[c]) & ~(1 << u))
```
```python
        if self.fusion_mode == "zhang_max":
            ep, en = float(self.eff_pos[:, c].max()), float(self.eff_neg[:, c].max())
        else:
            ep, en = float(self.eff_pos[:, c].sum(dtype=np.float64)), float(self.eff_neg[:, c].sum(dtype=np.float64))
```

#### 5. Kiểm thử xác minh
- `test_d2_17_correlation_mitigator`: Kiểm tra `zhang_max` mặc định, bay lơ lửng `t=0..10` với `cooldown_s=5` cho `indep_pos_hits == 3`, và 2 quan sát âm sau 1 dương xóa bit `u` về `0`.

---

### D2-18 — Rủi ro RNG cảm biến: tràn số `int32` & khớp nối FoV trong `_sense_visible_v79`, chuyển luồng RNG âm thầm trong `sensing_v267.py` & đóng gói bitfield không mặt nạ
- **Mức độ**: `MEDIUM` | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt**: `P2`

#### 1. Nguyên nhân gốc
(1) `e * 2654435761` tràn số có dấu `int32` và một biến `rng` tuần tự bị lệch chuỗi khi tòa nhà che khuất ô; (2) `_sense_visible_radius_v267` gán cứng `counter_rng = 1`, khiến quét `fov_radius_m != 50.0` trên `scene_v240=False` âm thầm đổi chế độ RNG; (3) `mission_rng_v249.py` OR không mặt nạ và `attempt << 41` va chạm bit `episode` khi `episode >= 524288`.

#### 2. Bằng chứng
- `mission_v79_kernels.py:226, 272`; `sensing_v267.py:20-23`; `mission_rng_v249.py:25-37, 56`.

#### 3. Đối chiếu Fix A vs Fix B
- **PARTIAL AGREEMENT — FIX B PREFERRED**: Cả hai sửa giống nhau lỗi tràn `wp.uint32`, truyền `counter_rng: int` vào `sensing_v267.py`, và thêm bitmask + hằng số Weyl `0x9E3779B97F4A7C15` vào `mission_rng_v249.py`. **Fix B vượt trội hơn** vì giải quyết triệt để luôn lỗi khớp nối thứ tự FoV tại dòng 272 bằng cách băm theo `cid` (`base_h ^ (wp.uint32(cid) * wp.uint32(2246822519))`) thay vì để `wp.randf(rng)` tuần tự như Fix A.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**1. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_rng_v249.py:25-37, 54-57`**
```python
    @wp.func
    def _world_episode_v249(world: int, episode: int) -> wp.uint64:
        return ((wp.uint64(episode) & wp.uint64(0x7FFFF)) << wp.uint64(13)) | (wp.uint64(world) & wp.uint64(0x1FFF))

    @wp.func
    def _sensor_counter_v249(world: int, episode: int, uav: int, tick: int, cell: int) -> wp.uint64:
        return ((_world_episode_v249(world, episode) << wp.uint64(23))
                | ((wp.uint64(tick) & wp.uint64(0x7FF)) << wp.uint64(12))
                | ((wp.uint64(uav) & wp.uint64(0x7)) << wp.uint64(9))
                | (wp.uint64(cell) & wp.uint64(0x1FF)))

    @wp.func
    def _target_counter_v249(world: int, episode: int, cell: int) -> wp.uint64:
        return (wp.uint64(1) << wp.uint64(63)) | (_world_episode_v249(world, episode) << wp.uint64(9)) | (wp.uint64(cell) & wp.uint64(0x1FF))
    ...
        while word < threshold:
            attempt = attempt + wp.uint64(1)
            word = _splitmix64_v249(counter ^ salt ^ (attempt * wp.uint64(0x9E3779B97F4A7C15)))
```
**2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:226, 272`**
```python
        else:
            base_h = (wp.uint32(seed) ^ (wp.uint32(e) * wp.uint32(2654435761))
                      ^ (wp.uint32(ep_id[e]) * wp.uint32(11939))
                      ^ (wp.uint32(u) * wp.uint32(131)) ^ (wp.uint32(t) * wp.uint32(1013)))
        ...
                draw = (
                    _sensor_uniform_v249(salt, e, int(ep_id[e]), u, t, cid)
                    if counter_rng != 0
                    else wp.randf(wp.rand_init(_mix_seed_v103(int(base_h ^ (wp.uint32(cid) * wp.uint32(2246822519))))))
                )
```
**3. `sensing_v267.py:10-23`, `mission_v79.py:425-426`, `mission_v80.py:377-378`**: Thêm đối số `counter_rng: int` vào `_sense_visible_radius_v267` và truyền `int(p.scene_v240)`.

#### 5. Kiểm thử xác minh
- `test_d2_18_rng_crn_and_high_episode`: Trên `scene_v240=False`, chạy `fov_radius_m=50.0` vs `50.001` cho kết quả giống hệt nhau trên các ô chung; kiểm tra `_target_rank_v249` với `episode=600000` không va chạm bit.

---

### D2-19 — Trần bão hòa UQ8.8 (`255.996`) khi `ds_aoi_eta == 0.0` và bẫy triệt tiêu về `0` dưới `0.001953`
- **Mức độ**: `MEDIUM` | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt**: `P2` *(chốt tham số ở P0 cùng `D2-01`)*

#### 1. Nguyên nhân gốc
Khi `static_raw_count=False` và `eta == 0.0`, UQ8.8 bão hòa ở `255.996`; còn khi `eta > 0`, `round(p * 256.0)` làm tròn số đếm đã suy giảm dưới `0.5/256` thành `0`, xóa sổ vĩnh viễn bằng chứng cũ sau ~312 giây ở `eta = 0.02`.

#### 2. Bằng chứng
- `mission_v79_kernels.py:296-297` và `inject_v67.py:66-67`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai cấm `static_raw_count=False` khi `eta == 0.0` (đã ghép vào `D2-01`) và đặt sàn tối thiểu `1 LSB` (`1/256`) khi `p > 0.0` hoặc `n > 0.0`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
**`mission_v79_kernels.py:296-297` và `inject_v67.py:66-67`**
```python
                net.ledger_pos[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(p * 256.0)), 1 if p > 0.0 else 0, 65535))
                net.ledger_neg[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(n * 256.0)), 1 if n > 0.0 else 0, 65535))
```

#### 5. Kiểm thử xác minh
- `test_d2_19_uq88_fail_closed_and_lsb_floor`: Xác nhận `(static_raw_count=False, ds_aoi_eta=0.0)` ném `ValueError`; thăm lại ô sau `dt=400s` ở UQ8.8 (`eta=0.02`) vẫn giữ `ledger_pos >= 1`.

---

### D2-20 — Bất nhất biên miền tại `x == 1000.0` / `y == 1000.0` giữa các kernel Sensing, Local DS và Blackout
- **Mức độ**: `LOW` | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt**: `P3`

#### 1. Nguyên nhân gốc
`_sense_visible_lane_v249:215` và `_native_cell_local_fu_v280:26` chấp nhận `<= 1000.0` (tạo ra `cx = 20`), trong khi `_in_blackout_v67:138` dùng nửa mở `[0.0, 1000.0)`.

#### 2. Bằng chứng
- `mission_v79_kernels.py:215`, `zhang_local_ds_v280.py:26`, `phy_v67.py:138`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)**: Cả hai chuẩn hóa toàn bộ về miền nửa mở `[0.0, 1000.0)`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
```python
# mission_v79_kernels.py:215
        if x < 0.0 or x >= 1000.0 or y < 0.0 or y >= 1000.0:
            return

# zhang_local_ds_v280.py:25-28
        if outside_is_unknown != 0 and (
            pos[e, u, 0] < 0.0 or pos[e, u, 0] >= 1000.0
            or pos[e, u, 1] < 0.0 or pos[e, u, 1] >= 1000.0
        ):
```

#### 5. Kiểm thử xác minh
- `test_d2_20_boundary_half_open_1000m`: Đặt UAV tại `(1000.0, 500.0)` ở chế độ không shield; xác nhận sensing bỏ qua sạch, `local_ds_from_world_v280` trả `(0.0, 1.0)` và `_in_blackout_v67` trả `0`.

---

### D2-21 — Lỗi gán cứng & thiếu kiểm định đầu vào trong Harness và Tiện ích CPU
- **Mức độ**: `LOW` | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt**: `P3`

#### 1. Nguyên nhân gốc
(1) `peer_ds_evidence_v340.py` gán cứng `steps=24`, `device='cpu'`, `6` UAV gây cắt cụt tập khi `peer_steps + gcs_steps > 24`; (2) `aoi_metrics.py` chấp nhận `bool` và mặc định `dt = 1.0`; (3) `coverage_metrics.py` không kiểm tra miền `[0, num_cells)` và tính duy nhất của `legal_ids`; (4) `keyed_rng.py` lỗi cận trên `<= (1 << 32)` thay vì `<`; (5) `gimbal_cone.py` chấp nhận `bool` cho `max_step_rad`.

#### 2. Bằng chứng
- `peer_ds_evidence_v340.py:52, 61, 66, 69, 82`; `aoi_metrics.py:19-28`; `coverage_metrics.py:9-18`; `keyed_rng.py:13`; `gimbal_cone.py:45`.

#### 3. Đối chiếu Fix A vs Fix B
- **FULL AGREEMENT (HIGHEST CONFIDENCE)** trên cả 5 tệp. Hợp nhất kiểm tra `isinstance(..., bool)` trên số thực của Fix B trong `aoi_metrics.py` và kiểm tra `dtype` nguyên (từ chối `bool`/float) của Fix A trong `coverage_metrics.py`.

#### 4. Giải pháp tối ưu đề xuất (Exact Code)
1. **`scripts/gpu/peer_ds_evidence_v340.py:51-85`**: Truyền `steps=max(24, peer_steps + gcs_steps)`, `device=device`, và dùng `n_uav = int(world.network.dims.n_uav)` + `world.device` thay vì gán cứng `6` / `'cpu'`.
2. **`research/zhang_xue/src/zhang_xue/environment/aoi_metrics.py:10-29`**: Dùng `type(...) is int`, từ chối `bool` ở cả tham số float, thêm đối số `dt_s: float = 1.0` (`> 0.0`, hữu hạn) và nhân `float(dt_s)` vào số hạng tăng dần.
3. **`research/zhang_xue/src/zhang_xue/environment/coverage_metrics.py:9-19`**:
```python
    legal_raw = np.asarray(legal_ids)
    if legal_raw.ndim != 1 or legal_raw.size == 0 or legal_raw.dtype == np.bool_ or not np.issubdtype(legal_raw.dtype, np.integer):
        raise ValueError("legal_ids must be a non-empty 1D integer sequence")
    legal = legal_raw.astype(np.intp, copy=False)
    num_cells = int(own_seen.size)
    if int(legal.min()) < 0 or int(legal.max()) >= num_cells:
        raise ValueError(f"legal_ids out of range [0, {num_cells})")
    if int(np.unique(legal).size) != int(legal.size):
        raise ValueError("legal_ids must not contain duplicates")
```
4. **`research/zhang_xue/src/zhang_xue/sensing/keyed_rng.py:13-15`**: Từ chối `bool`/không phải `int` và sửa cận trên thành `< (1 << 32)` cho `episode` và `tick`.
5. **`research/zhang_xue/src/zhang_xue/sensing/gimbal_cone.py:45`**: `if isinstance(max_step_rad, bool) or not math.isfinite(max_step_rad) or max_step_rad <= 0: raise ValueError(...)`.

#### 5. Kiểm thử xác minh
- `test_d2_21_harness_and_utilities`: Chạy `run_peer_then_mule_v340(peer_steps=15, gcs_steps=20)` xác nhận `episode_step == 35`; kiểm tra mọi đầu vào `bool`, chỉ số âm/trùng lặp, và `episode = 1 << 32` đều ném `ValueError`.

---

## 3. Hướng Dẫn Ra Quyết Định Cho Các Hạng Mục Thiết Kế / Đánh Đổi Nghiên Cứu (`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`)

Cả Fix A và Fix B đồng thuận 100% trên toàn bộ 4 hạng mục dưới đây (cùng với `D2R-01` đã bị bác bỏ là cảnh báo sai vì `eq26_footprint_from_world_v287:85` đã chặn đầu vào):

| Mã Log | Tệp:Dòng | Bản chất & Đánh đổi | Quyết định khuyến nghị |
| :--- | :--- | :--- | :--- |
| **D2R-02** | `mission_v79_kernels.py:218-239` | Dùng `floor(x / 50.0)` chia `[0, 1000)` thành đúng 20 ô đều `50 m` (`0..19`) và hỗ trợ FoV hình tròn `fov_radius_m` cho kịch bản đô thị. | **Giữ nguyên thiết kế.** Khi đã áp dụng `D2-20` (`[0, 1000)`), `cx == 20` không thể xảy ra. |
| **D2R-03** | `gimbal_cone.py`, `keyed_rng.py`, `mission_v79_parameters.py:189-195` | Hai mô-đun thử nghiệm chỉ hỗ trợ CPU, đã có chốt fail-closed ném `ValueError` trên Warp trong `from_scenario_v79`. | **Giữ cơ chế fail-closed.** Chỉ áp dụng vá kiểm định đầu vào ở `D2-21`; chỉ port sang Warp nếu sau này có hạng mục nghiên cứu 3D gimbal riêng. |
| **D2R-04** | `dempster_shafer.py:297-300` | Giữ hằng số legacy `DENG_MAX_BITS = log2(3)` song song với `DENG_THEORETICAL_MAX_BITS = log2(5)`. | **Giữ bí danh tương thích ngược.** Bắt buộc dùng `DENG_THEORETICAL_MAX_BITS` trong toàn bộ mã và kiểm thử mới. |
| **D2R-05** | `mac_delivery_v383.py:218-219`, `sensing_v267.py`, `mission_v288.py`, `gcs_information_gain_v387.py` | Toàn bộ kernel Domain 2 hiện an toàn đa luồng trên lưới `(E,)`, `(E, 6)`, `(E, 400)`. Dòng `s.next_pid[e] = pid + 1` là rủi ro tiềm ẩn chỉ khi song song hóa MAC theo radio. | **Không bắt buộc đổi ngay.** Khuyến nghị tùy chọn đổi 1 dòng sang `pid = wp.atomic_add(s.next_pid, e, 1)` (giống `inject_v67.py:375`) để phòng ngừa tương lai với chi phí bằng 0. |

---

## 4. Kiểm Tra Vệ Sinh Mô-đun (`<= 500` LOC)

Nhờ tách hàm toán học DS vào `mission_v79_ds.py` và bộ đếm $\theta_t^k$ vào `blackout_aoi_v395.py`, **100% tệp mã nguồn sau khi vá đều giữ nguyên chuẩn `<= 500` LOC**:
- `mission_v79_kernels.py`: `499 -> ~496` LOC (**PASS**)
- `mission_v79_ds.py`: `62 -> ~135` LOC (**PASS**)
- `blackout_aoi_v395.py` *(mới)*: `0 -> ~46` LOC (**PASS**)
- `mission_v79.py`: `463 -> ~478` LOC (**PASS**); `mission_v80.py`: `424 -> ~438` LOC (**PASS**)
- `mac_delivery_v383.py`: `264 -> ~285` LOC (**PASS**); `gcs_information_gain_v387.py`: `71 -> ~98` LOC (**PASS**)
- Toàn bộ các tệp còn lại: `<= 485` LOC (**PASS**).
