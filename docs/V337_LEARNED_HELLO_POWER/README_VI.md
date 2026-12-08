# V337 — UAV học công suất HELLO per-UAV / per-frame với UavNetSim A2A DSDV

## Mục tiêu đã triển khai

Đây là **nhánh thí nghiệm bổ sung** xuất phát từ V336 SHA `9724cd3` (V336 không bị sửa và không có chuyện thay nguồn upstream UavNetSim). Mỗi UAV có thể học chọn `P_HELLO` trong khoảng **[0.025, 0.50] W**, theo từng bước điều khiển dài **1 giây**, áp dụng lên **những HELLO được phát thực sự** ở bước đó. HELLO vẫn do DSDV tạo định kỳ mỗi **0.5 s + jitter 1–2 ms** và phát broadcast, nên UAV **không cần biết trước danh tính hàng xóm**. UavNetSim/DSDV cung cấp đường truyền & neighbor state qua SINR/PHY và bảng định tuyến.

- `P_DATA = P_MAC_ACK = P_network_ACK = 0.1 W` **cố định**. Đầu tiên chỉ học P_HELLO để cô lập nguồn đóng góp; không bật học người nhận DATA hoặc DATA Tx trong lần này.
- Không nhân giả hệ số vào channel gain. PHY dùng snapshot **công suất thật của từng main MAC frame** tại bắt đầu phát, và tính desired power, nhiễu, CCA/SINR theo công suất đã chốt. ACK sidecar và DATA tiếp tục dùng công suất upstream cố định.
- Hình học và sensor/DS V336 giữ nguyên: **h=100m, FoV target=obstacle=peer=100m, Pd=.90, Pf=.10**, 6 UAV, 15 targets, 10 buildings, 3 no-network, vmax40, amax8. Đây **chưa phải** thay thế oracle FoV peer bằng decoded HELLO telemetry; V336 vẫn có FoV peer trừu tượng ở nhánh gốc, nhưng policy HELLO **không đọc** FoV đó.
- DSDV HELLO **90 byte** gốc vẫn không chứa (x,y,vx,vy) cho Actor. Actor power sử dụng chỉ `route_hop`/`route_dist`/`route_expiry` của chính nó + queue, pin, lịch sử Tx và thời gian. Không có full peer positions, global channel gain hay hidden target truth trong observation.
- Một **auxiliary TD3-style decentralized actor / twin centralized critics** (shared 16D actor, action scalar) học HELLO power. Twin Q, target policy smoothing, delayed actor update, Polyak target cập nhật. **Chưa phải policy MATD3 đồng thời học di chuyển và HELLO Tx**; motion trong pilot đứng yên hoặc đi waypoint để cô lập hiệu ứng wireless. Không tuyên bố là vanilla MATD3 baseline, vốn nguyên trạng tại V336.

## Năng lượng và pin

Khi radio đang phát gói HELLO:

\[
P_{\mathrm{TX,DC}}=P_{\mathrm{circuit}}+\frac{P_{\mathrm{HELLO}}}{\eta},
\quad P_{\mathrm{circuit}}=0.5\,\mathrm W,\quad \eta=0.2.
\]

V336 đã trừ theo `tx_airtime` cho tất cả DATA/HELLO/ACK tại P=0.1W. V337 tích lũy **HELLO airtime chính xác**, với cơ chế trừ cộng prefix nếu gói kéo qua ranh giới bước; sau đó trước khi tính năng lượng bay trừ thêm

\[
\Delta E_{\mathrm{HELLO}}=\frac{P_{\mathrm{HELLO}}-0.1}{0.2}T_{\mathrm{HELLO}}.
\]

Tổng năng lượng TX thực của HELLO = `1.0 W * T_hello + hello_extra_energy_j`. `HELLO=360µs`, vậy ở P=0.025W -> 0.225mJ/gói, ở 0.1W -> 0.36mJ, ở 0.5W -> 1.08mJ. `full_step_reserve_j` dành năng lượng theo mức tối đa 0.5W cho pilot để ngăn bước thiếu pin; nguồn V336 vẫn chỉ reserve P=0.1W. CPU Warp uses Kahan-compensated battery arithmetic as before. **Mô hình chưa tính công suất RX/IDLE riêng hoặc hiệu suất PA phụ thuộc công suất đo thực nghiệm.**

## Chạy trên Ubuntu (đường dẫn chính là thư mục của nhánh V337)

```bash
export PYTHONPATH=research/zhang_xue/src:.
# 9 unit / causality / baseline parity checks
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v337_learned_hello_power_cpu.py
# CPU trainable power-only + held-out paired 25/100/500mW ablations:
/home/aduy/miniconda3/bin/python scripts/gpu/train_hello_power_v337.py \
  --envs 32 --steps 24 --motion-mode patrol \
  --batch-size 64 --learning-starts 4 --updates-per-step 2 \
  --output /tmp/v337_patrol.json
# Stationary causal smoke:
/home/aduy/miniconda3/bin/python scripts/gpu/train_hello_power_v337.py \
  --envs 8 --steps 15 --motion-mode stationary \
  --output /tmp/v337_stationary.json
```

`--device cuda:0` cho phép gọi cùng implementation trên GPU, nhưng **CUDA parity chưa được chạy trên host hiện tại**; không được ghi GPU PASS từ mã nguồn tự biên dịch/CPU Warp. Không khởi động training GPU trả phí hay 20K episodes chỉ từ lệnh này. Không tự động ghi checkpoint; chỉ tạo JSON ở `--output` nếu đường dẫn chưa tồn tại.

## Kết quả thử CPU (2026-12-08)

1. 9 targeted tests PASS: P_HELLO 25mW không giải mã được HELLO trong link threshold, 100/500mW giải mã; CCA và interference phụ thuộc P_HELLO; P=100mW hoàn toàn trùng baseline khi opt-in; công suất không đổi giữa frame; `airtime`/năng lượng chia ranh giới bước đúng.
2. Hồi quy thêm: **84 PASS, 6 SKIP** (CPU), gồm `test_v336`, `test_v327`, `test_v316` và `test_v308` DSDV/source SimPy timeline. SKIP là các case CUDA chưa có GPU, không phải PASS.
3. TD3 auxiliary 32env×24 steps, `patrol`, **40 updates**, valid held-out seed1043. Đối chứng trong 24 steps hiện **chưa chứng minh học tốt hơn**. Có thể nguồn 25mW đã đủ trong topologies ban đầu và năng lượng phát HELLO rất nhỏ so với bay.

| Đối chứng held-out 32 env x 24 steps, seed 1043 | Số direct links cuối | HELLO TX energy toàn bộ UAV (J) |
|---|---:|---:|
| cố định 25mW | 250 | 3.1259 |
| cố định 100mW | 251 | 4.9151 |
| cố định 500mW | 251 | 14.6340 |
| learned auxiliary TD3 | 252 | 7.0441 |

Nguồn là báo cáo JSON tại `/tmp/v337_hello_power_patrol_cpu32x24_20261208.json`, **không phải kết quả mô phỏng quy mô lớn hay đánh giá thống kê nhiều seed**. Chạy đa seed, episode dài, so PDR/hello success, latency/blackout/energy và so sánh full MATD3 nav trước khi khẳng định có lợi cho Q1.

## Thiếu gì trước khi đưa thành full research run?

- Joint MATD3 action `[force_xy2, P_HELLO]` với replay/target/critic đồng nhất và policy nguồn so sánh; chưa nối auxiliary power head vào fullflow navigation MATD3 20K episodes.
- Để Actor **biết peer position bằng network** (thay vì FoV oracle), cần HELLO có telemetry x/y/vx/vy/timestamp hoặc giao thức tương đương, nhận/expiry đúng khi PHY thành công; đây là một thay đổi packet + observation riêng, cần đo airtime/energy tăng và không gọi là UavNetSim HELLO90 source-equivalent.
- Chưa có phần học recipient/DS peer dissemination; chưa có P_DATA học; RX và idle battery còn thiếu, và GPU CUDA parity chưa được xác lập.
- HELLO power control là extension **không có trong source UavNetSim gốc**. Không tuyên bố packet-level parity với nguồn ở chế độ học P_HELLO; chỉ có hồi quy khi feature tắt hoặc P_HELLO=0.1W.
