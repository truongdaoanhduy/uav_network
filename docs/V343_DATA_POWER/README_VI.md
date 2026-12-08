# V343 — Per-frame `P_DATA` điều khiển độc lập với `P_HELLO` và ACK

**Nhánh:** `experiment/v343-data-power-frame-20261208` từ V342; V336–V342 giữ nguyên trên GitHub. V343 opt-in **CPU-only** (không có CUDA parity), chưa có DATA-power learned actor, sẽ thêm vào joint policy ở phiên bản tiếp theo.

## Code và cơ chế vật lý

- Source `state_v67.py`/`layout_v67.py`/`runtime_v67.py` thêm `data_power_control`, `data_power_setting` `(envs,7)`, `data_tx_airtime_us` và `data_extra_energy_j`; flag mặc định OFF. `reset_v67.py` khởi tạo theo 100mW và 0J.
- `mac_v67.py::_start_v67`: khi và chỉ khi frame thực sự bắt đầu `ST_TX`, unicast `nh>=0`, `is_ack==0`, `q_type=PKT_DATA`, snapshot riêng `data_power_setting[e,tx]` vào `frame_tx_power`. HELLO vẫn từ `hello_power_setting`. MAC ACK (`ST_TX_ACK`) và network-layer `PKT_E2E_ACK` vẫn 100mW; direct PHY ACK sidecar vẫn 100mW. Khi frame đang phát, thay action không thay công suất; retry kế tiếp snapshot lại tại TX start.
- Signal desired, noise/SINR, overlap interference/CCA đều dùng `frame_tx_power` của main DATA frame, không nhân giả một coefficient bên ngoài PHY.
- `events_v67.py` cộng airtime TX DATA thực trong frame completion và điều chỉnh chính xác phần đã chia qua cửa sổ 1s (`carry_us`). Điều chỉnh PA DC: `Delta E_DATA = (P_DATA-0.1W)/0.2 * T_DATA`, *không* tính lại 0.5W circuit vì base energy đã được tính. `data_power_v343.py` dùng Kahan battery+compensation; `mission_v80.py` gọi ngoài `apply_hello_extra_energy_v337` với flag mới. GCS TX không bị trừ vào UAV battery.
- `scripts/gpu/data_power_world_v343.py`: `step_radio_power(xy,destination,p_hello,p_data)` theo từng UAV và mỗi bước; phạm vi `[0.025,0.5]W` độc lập. Power mới không phát nếu không có frame DATA thật.

## Kiểm thử CPU

8/8 bài `tests/test_v343_data_power_frame.py` PASS: power25/100/500 thay đổi real DATA airtime/battery delta, SILENT không có DATA TX energy, thay power trong khi frame đang chạy không đổi frame, 100mW DATA parity ở trajectory, ACK fixed, lỗi action bị reject trước step, per-node independent settings, probe kênh yếu với same gain 3e-11: **DATA 25mW không được giải mã**, DATA 500mW **được giải mã và có PHY ACK**, không MAC overflow.

Full regression V343→V336 + UavNetSim DSDV tests: **125 PASS, 6 CUDA SKIP**. 100x-solo network-critical audit: PASS (self-review). Không có CUDA driver, nên không thể xác minh CPU↔GPU parity. Không khẳng định PHY model bằng phần cứng thực hoặc tương đương toàn phần SimPy.

## Chưa làm

1. Kết hợp `P_DATA` thành action learned thứ 4 của hybrid MATD3 (V342 mới học XY2+P_HELLO+dest8).
2. Năng lượng RX/IDLE/CCA, PA efficiency phụ thuộc công suất/hardware profile; chỉ TX DC estimate có cơ sở toán.
3. Multi-seed long-run, GPU CUDA parity, full env1024 × 20K episodes.

Run lại:

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v343_data_power_frame.py
```
