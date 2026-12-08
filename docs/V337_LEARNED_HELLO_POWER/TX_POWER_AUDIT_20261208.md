# V337 — Kiểm toán Tx power của HELLO, DATA và ACK (8/12/2026)

**Phạm vi:** nhánh `experiment/v337-learned-hello-power-20261208`, gốc commit `19dd6e8`; kiểm toán trên CPU Warp, đối chứng V336 và mã nguồn UavNetSim đã ghim. Không thực hiện chạy CUDA hoặc training 20K episodes. Đây là **self-review**, không phải đánh giá độc lập.

## 1. Bằng chứng code: các luồng phát khác nhau

| Loại frame | Công suất V337 | Trạng thái học | Nơi xác nhận |
|---|---|---|---|
| DSDV HELLO (kể cả periodic/triggered) | Mỗi UAV chọn `[0.025, 0.5]` W tại mỗi tick, snapshot lúc frame TX bắt đầu | Auxiliary TD3 | `hello_power_world_v337.py`, `mac_v67.py::_start_v67` |
| Unicast DATA + retransmission | `p.tx_power_w=0.1 W` | Không học | `mission_v80.py::step` -> `runtime_v67.py::step` -> `mac_v67.py::_start_v67` (`nh>=0`) |
| MAC ACK frame | `0.1 W` | Không học | `mac_v67.py::_start_v67` (`is_ack==1`) |
| UavNetSim DSDV direct PHY/network ACK sidecar | `0.1 W` | Không học | `events_v67.py::_v316_start_source_direct_ack`, `mac_v67.py::_source_frame_sinr_v319` (`kind>=1`) |
| GCS phát HELLO | `0.1 W` | Không học | `hello_power_world_v337.py::step_hello_power` (gán GCS `.1`) |

**Quan trọng:** `HELLO` tác động *gián tiếp* tới khả năng nhận DATA/ACK qua nhiễu và CCA. “DATA cố định 100mW” KHÔNG có nghĩa xác suất nhận DATA giữ nguyên khi tất cả UAV tăng HELLO lên 500mW.

Một điểm khoa học nữa: `enable_tx_power_control: false` trong YAML V336 thuộc cơ chế cũ; V337 bật **`hello_power_control_v337=True`** độc lập, chỉ trong `HelloPowerWorldV337`. Không có đầu ra `P_DATA` học được và không thể đổi `p.tx_power_w` khỏi 0.1 trong V337 (validation sẽ từ chối). Không khẳng định code có cả power-learning cho DATA.

## 2. Kiểm thử trực tiếp TX thực tế

File: `tests/test_v337_tx_packet_power_audit.py` (6 bài test mới).

- Phát **DATA 20B** thật, thiết lập `HELLO power setting` của sender là **500mW** nhưng cho `hello_due=NEVER` để cô lập DATA. Bắt được **DATA PHY = 100mW**; GCS nhận **1 DATA thành công**, có **1 network ACK được giải mã thành công**.
- Airtime thực trong trace này: DATA **312µs**, network ACK **120µs**. HELLO airtime = **0µs**, `hello_extra_energy_j=0`: HELLO power *không* chui nhầm vào điện năng DATA/ACK.
- Dùng kernel kiểm tra DATA thật trong mô hình overlap DSDV: **P_DATA=100mW** bất kể HELLO của UAV gây nhiễu bằng 25/100/500mW. Khi tăng HELLO power, mẫu thử có SINR DATA giảm vì **nhiễu nhận tại GCS tăng**. Đây là hành vi vật lý mong muốn.
- Trường hợp ACK PHY sidecar cùng radio và HELLO phát đồng thời: **ACK desired power luôn = 100mW**, còn HELLO 500mW đóng góp vào mẫu nhiễu. Không lấy nhầm power của HELLO cho ACK.
- Kiểm toán pin UAV với 1 tick chạy đủ MAC: HELLO 500mW vs 100mW có airtime bằng nhau, chênh lệch năng lượng hiệu chỉnh lý thuyết **1.44mJ/UAV** ở hai lần HELLO 360µs. Bộ Kahan float32 ghi nhận chênh lệch đúng trong dung sai **1e-5 J** sau quy đổi (`battery-battery_comp`). Không thấy double-charge ở trường hợp đã kiểm.

## 3. Công thức năng lượng trong mã nguồn

`mission_v80_shield.py` và `zhang_no_shield_v284.py` vẫn tính năng lượng RF ban đầu theo mọi airtime (HELLO + DATA + ACK) bằng `pa_dc_w` của **P_DATA cố định 0.1W**:

\[
P_{\mathrm{TX,DC}}(P)=0.5+P/0.2\quad\mathrm W,
\]

\[
E_{\mathrm{radio}}=\underbrace{1.0\,T_{\mathrm{all\ TX}}}_{\text{base 0.1W}} +
\underbrace{\sum_{k\in\mathrm{HELLO}}\frac{P_k-0.1}{0.2}\,T_k}_{\text{correction for HELLO only}}.
\]

Với 1 HELLO 90B=360µs: 25mW -> 0.225mJ; 100mW -> 0.36mJ; 500mW -> 1.08mJ. Một DATA gói 20B trong trace trên 312µs: 0.312mJ khi P_DATA=0.1W; một network ACK 120µs: 0.12mJ khi P_ACK=0.1W. Trường hợp phát lại tính theo airtime thực. Đây là **công thức mô phỏng dưới giả định PA hiệu suất 20%, công suất mạch 0.5W**, chưa đo từ phần cứng vô tuyến cụ thể; **không** bao gồm RX và idle/listening energy.

## 4. Kiểm thử nguồn và tải lớn

- `pytest` cho 8 nhóm kiểm thử V337, V336, DSDV, UavNetSim-source MAC/ACK, SimPy/Warp, energy: **90 PASS, 6 SKIP** (CUDA không có trên host). Chưa có parity GPU.
- Smoke CPU `train_hello_power_v337.py --envs 1024 --steps 5 --motion-mode stationary --batch-size 256 --learning-starts 1 --updates-per-step 2`: **1024 env × 5 steps; 8 lần cập nhật auxiliary TD3; không crash/overflow bị báo**. `mean_power_w=0.2863 W`; tổng airtime HELLO 22.1184 s cộng theo tất cả UAV/env/step; năng lượng điện HELLO tổng **42.7176 J**. Đây là CPU pilot, không phải full-flow DATA training.
- **Pilot học HELLO chính vẫn đặt `silent=0` cho DATA ứng dụng** ở `scripts/gpu/train_hello_power_v337.py`: *KHÔNG* dùng kết quả pilot 1024x5 để khẳng định DATA PDR hay ACK tốt lên. Có DATA/ACK thật trong các **test kiểm toán riêng**.

## 5. Các vấn đề còn tồn tại, phân biệt với lỗi đã kiểm

1. `P_DATA`, `P_MAC_ACK`, `P_network_ACK` **chưa được học**, chỉ cố định 100mW. Học đồng thời chúng cần policy/action, PHY snapshot, ACK feedback và kiểm chứng pin khác.
2. RX/IDLE/listening power chưa có trong tổng battery. Không kết luận “đã mô phỏng đầy đủ năng lượng mạng”.
3. HELLO 90B DSDV hiện không gửi peer pose/velocity cho actor; actor power dùng trạng thái neighbor/routing đã giải mã, nhưng Actor tránh va chạm V336 vẫn dùng FoV peer 2D từ simulator. Muốn thay cần protocol/observation revision có timestamp.
4. Trong thử nghiệm không gửi DATA, reward của auxiliary TD3 chỉ tối ưu liên kết và HELLO energy, **chưa đồng tối ưu AoI, PDR, DATA delivery hay mission MATD3**. Không dùng những kết quả đó để khẳng định learned policy thắng baseline.
5. Power phụ thuộc quyết định Actor trước frame, cần validate nhiều seed, hoạt động qua phân đoạn network/blackout và CUDA parity trước khi phát biểu Q1 thực nghiệm.
6. Phần mềm học HELLO power là extension của dự án, không có trong UavNetSim gốc. **Chỉ so parity khi feature tắt hoặc HELLO=0.1W; không gọi chế độ học là source-equivalent.**

## Tái chạy

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v337_tx_packet_power_audit.py \
 tests/test_v337_learned_hello_power_cpu.py \
 tests/test_v336_alt100_dynamic_fov_cpu.py \
 tests/test_v327_hello_telemetry_actor_ablation.py \
 tests/test_v327_dsdv_fifo_source_capacity.py \
 tests/test_v316_source_multi_hop_packet_traces.py \
 tests/test_v308_upstream_simpy_timeline_parity.py \
 tests/test_v102_warp_energy_runtime.py
```
