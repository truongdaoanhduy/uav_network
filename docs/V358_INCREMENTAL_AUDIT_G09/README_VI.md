# V358 — G09: năng lượng Zeng/HELLO/DATA/RX-IDLE, bảo toàn pin và preflight

Nhánh `experiment/v358-incremental-audit-g09-energy-20261208` kế thừa V357 `a491da33e8708fb6758cae7e953423a7c3e49915`. Đã kiểm thử bằng Python `/home/aduy/miniconda3/bin/python` trên Sandbox của người dùng. Chỉ Warp **CPU**: CUDA driver không có, **không** tuyên bố 1024 env / GPU / 20.000 episodes đã chạy. Tự rà soát 100x là **SELF-REVIEW** cùng AI, không phải independent reviewer.

## 1. Các đường tính năng lượng đã kiểm tra

- **Năng lượng bay theo steady Zeng + thiết bị phụ:** `_move_nominal_force_v284` và `mobility/rotary_energy.py`, trên **vận tốc đã thực thi** (2D lực, không shield) chứ không lấy action được yêu cầu. Đơn vị J/tick. `P0=79.86W`, `Pi=88.63W`, `U_tip=120m/s`, `v0=4.03m/s`, `d0=.6`, `rho=1.225`, `s=.05`, `A=.503m²`, avionics=15W. **Không** có acceleration-energy opt-in trong cấu hình V345; không được mô tả mô hình steady như gồm luôn `∆KE`.
- **HELLO/DATA:** RF PA baseline `0.5+P_TX/0.2 W`, TX mặc định 0.1 W → 1.0 W DC; HELLO và DATA chọn riêng 0.025–0.5W, thay đổi chỉ khi PHY thực sự phát packet, lưu `frame_tx_power`. Các correction hiện có `hello_extra_energy_j`, `data_extra_energy_j` đo từ airtime thật; không áp công suất DATA đã chọn lên MAC ACK hoặc E2E ACK. GCS không được tính vào pin sáu UAV.
- **RX/IDLE:** `apply_radio_listen_energy_v345` trừ `IDLE_W×(1−t_TX) +(RX_W−IDLE_W)×min(t_decoded_RX, 1−t_TX)`. Mô hình tách TX/RX, có giới hạn RX airtime thành công và thời lượng mỗi tick, dùng số liệu MAC thật. Pin Kahan `battery-battery_comp` kiểm tra với oracle float64; radio gain/queue không được trừ trực tiếp thay cho airtime.
- **Pin cạn & fail closed:** `mute_unfunded_v252` ngắt RF trước MAC nếu pin không đáp ứng dự phòng một tick; `commit_retirement_v252` chỉ trừ hết pin khi cửa sổ MAC hoàn tất; `mission_v284` không di chuyển hoặc sensing UAV pin 0. MAC overflow trước commit không được cập nhật pin/positions/episode counter.

## 2. Lỗi RED đã tìm ra: RX công suất cao không có trong dự phòng pin

`GPUWorldV80` tính `full_step_reserve_j=steady_full_step_reserve_j(v_max,dt,0.5W)`, có TX DC tối đa 3 W. Nhưng `RadioListenWorldV345` cho phép một profile RX/IDLE **bất kỳ số hữu hạn có `RX>=IDLE>=0`**, không có ràng buộc RX<=3W. Do vậy dự phòng ban đầu **không còn là upper bound cho mọi profile được phép**.

Test đỏ `tests/test_v358_g09_energy_conservation.py::test_supported_high_rx_idle_power_requires_complete_tick_preflight_reserve` dùng `IDLE=10 W`, `RX=12 W` (stress case hợp lệ theo API, không tự nhận là giá trị tiêu thụ của radio 802.11b). Với kịch bản V345, `vmax=40m/s`, dự phòng cũ **804.638 J/tick**; mức dự phòng bảo thủ cần thêm `12-3=9 J` là **813.638 J/tick**. Trước sửa 1 FAIL tại phép so sánh upper bound. Điều này tạo rủi ro cho trường hợp UAV có pin sát dự phòng nhưng phát MAC trước khi biết có đủ năng lượng cho RX/tick.

### Sửa tại đúng world mở rộng V345, không fork Zeng/MAC

Trong `scripts/gpu/radio_listen_world_v345.py` sau `super().__init__(params)`, với `radio_listen_energy_v345=True` và `energy_full_step_preflight=True`:

```python
max_tx_dc_w = rf_pa_dc_power_w(0.5)  # 3W
self.full_step_reserve_j += params.dt_s * max(
    0.0, params.radio_rx_power_w_v345 - max_tx_dc_w
)
```

Cơ sở: chi phí radio TX và RX/IDLE được mô hình hóa theo các khoảng thời gian loại trừ nhau; upper bound của radio DC/tick là `max(P_TX_DC_max, P_RX) × dt`. Vì `RX>=IDLE` theo contract, không cần cộng RX với TX (nếu làm vậy sẽ phóng đại dự phòng). Không chạm công thức debit Zeng, packet traces, `radio_listen_v345` hoặc reward Zhang V357.

**GREEN sau sửa:** 1/1 lỗi gốc PASS; 4 trường hợp `RX<=3W` và không enabled giữ **đúng cùng số reserve** như trước; low-budget UAV ngắt phát/movement đúng. Mọi kiểm thử năng lượng liên quan đều PASS.

## 3. Oracle độc lập năng lượng thực tế

Ở 4 cấu hình `(P_HELLO,P_DATA,RX enabled)=(.025,.5,False),(.5,.025,True),(.1,.1,True),(.5,.5,True)` với 2 environments, 6 UAV, 4 ticks, điều khiển XY giả ngẫu nhiên seed cố định, so từng UAV từng tick:

`(battery_before - compensation_before) − (battery_after - compensation_after)` phải bằng:

`Zeng steady propulsion(speed_applied) + 15W avionics + 1W × actual_TX_airtime_seconds + measured_HELLO_PA_delta_J + measured_DATA_PA_delta_J + RX_IDLE_charged_J`.

Tính oracle `np.float64`, sai số tối đa cho phép `2.5e-3 J` do float32 Warp/Kahan. Kiểm thử packet thật, không giả lập `stats_gcs` hay bypass MAC. Bốn ca này và hai ca battery/upper bound, bốn ca default reserve, tổng **10 PASS trong file test mới**.

## 4. Bằng chứng kiểm thử chia nhỏ

| Kiểm thử | Kết quả |
|---|---:|
| RX/IDLE v345 cũ, active listening, successful decode, zero-profile parity, invalid profile | 4 PASS |
| DATA frame PA, no-DATA/no-extra energy, Kahan, source ACK fixed | 4 PASS trong selector |
| HELLO PA Kahan, source ACK independent | 2 PASS trong selector |
| Pin cạn/energy guard/MAC overflow v252 | 3 PASS trong selector |
| **Độc lập conservation + boundary V358** | **10 PASS** (1 case RED trước sửa) |
| **Curated G09 gate** `tests/test_v358_g09_source_gate.py` | **16 PASS** |
| G09 mandatory **fresh full-flow từ reset**, có Zhang Eq27/28 + real MAC/replay/auto-reset | **3 PASS** |
| Lock & attestation guard G09 | 2 PASS |
| Fail-closed closure protocol | 11 PASS |
| 100x solo critical self-audit, selected diff/test/invariant/smoke | 4/4 PASS |

Các hạng mục trên **có lặp ca**, không cộng lại thành tổng số độc lập. Hệ thống kiểm toán SHA xác nhận các đường production được review, không có giả định đã chạy toàn test suite.

## 5. Mở G01–G08 rồi kiểm lại từ đầu từng khóa

Vì đổi `scripts/gpu/radio_listen_world_v345.py` đã được SHA-protect trong G01–G08 từ V357, tất cả 8 gate bị đánh dấu `REOPENED` **trước khi sửa code**. Sau sửa, chỉ cập nhật SHA của file V345 đã review; các SHA khác giữ nguyên và phải khớp byte. Mỗi gate được chạy test riêng trong process mới, **và một full-flow mới từ reset**, chỉ sau hai stage PASS mới chuyển `LOCKED_CPU`. Cuối cùng mới đóng G09 bằng test riêng + full-flow mới.

| Gate | Test riêng | Fresh full-flow | Kết quả |
|---|---:|---:|---|
| G01 Action ingress | 13 PASS | 3 PASS | LOCKED_CPU |
| G02 HELLO | 8 PASS | 3 PASS | LOCKED_CPU |
| G03 DATA recipient | 9 PASS | 3 PASS | LOCKED_CPU |
| G04 PHY/CCA | 10 PASS | 3 PASS | LOCKED_CPU |
| G05 MAC/ACK | 4 PASS | 3 PASS | LOCKED_CPU |
| G06 DSDV | 17 PASS | 3 PASS | LOCKED_CPU |
| G07 DS/E2E ACK/AoI | 13 PASS | 3 PASS | LOCKED_CPU |
| G08 Zhang/reward | 16 PASS | 3 PASS | LOCKED_CPU |
| **G09 Energy** | **16 PASS** | **3 PASS** | **LOCKED_CPU** |

SHA manifest `docs/V349_INCREMENTAL_AUDIT/gates.json`; độc lập evidence `docs/V353_FULLFLOW_CLOSURE/evidence/G01.json`...`G09.json`. `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py` đều trả **9/9 VALID**. G10–G12 còn `PENDING`.

## 6. Giới hạn và trường hợp chưa xác nhận

- **CUDA driver không khả dụng** trong Sandbox: toàn bộ các số PASS là Warp CPU. Không có CPU/GPU parity hoặc throughput/energy test trên 1024 env/20K episodes.
- RX energy chỉ tính các frame **giải mã thành công**; failed receptions/demodulation cost được quy về IDLE, nên không phải đo điện phần cứng thực. P_IDLE/P_RX là đầu vào người dùng, **không phải tham số 802.11b chuẩn hóa**. Với profile mặc định 0.2/0.25W, bug reserve mới không gây khác biệt.
- Zeng module có hàm tăng tốc riêng nhưng production V345 `enable_accel_energy=false`; chỉ chứng minh steady Zeng với vận tốc thực, không nên gọi đây là điện năng tăng tốc đã được mô phỏng.
- Các kiểm tra packet/battery có giới hạn topology/seed/power; SHA và full-flow CPU không tương đương với chứng minh hình thức mọi trạng thái.
- Reward đã thay đổi ở V357, không sử dụng số liệu pilot hoặc checkpoint V345 cũ để so sánh như cùng MDP.

## 7. Tái hiện

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v358_g09_energy_conservation.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v358_g09_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v358_g09_gate_lock.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Tiếp theo G10 (CHƯA LÀM):** Actor observation 95D, local receiver cache/route mask, learned destination/HELLO/DATA power và chống oracle leakage; tiếp tục từng nhóm nhỏ, red→green, fresh full-flow trước mỗi lần khóa.
