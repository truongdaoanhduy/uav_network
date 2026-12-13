# Kiểm toán V395: tầng mạng UavNetSim và blackout Xue — CPU-first

**Ngày:** 13/12/2026. **Git base:** `ba22e593abfbf9821498954cce5c037e1492775c` (worktree vá riêng, chưa commit/chưa push). **Upstream UavNetSim:** `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. **Thiết bị:** NVIDIA Warp CPU 1.18.0; Clore không kết nối được, không có CUDA-driver trên Sandbox.

**Quan trọng:** 8 mã kiểm toán không nhất thiết là 8 lỗi triển khai độc lập. Giữ nguyên MATD3/MASAC canonical, HELLO/DATA/ACK độc lập 0.025–0.1 W, `ds_aoi_eta=0`, `static_evidence_mode=raw_u16_count`, blackout AoI reward vẫn bằng 0. Tất cả thay đổi PHY hoặc penalty làm lệch v395 phải có thí nghiệm tách biệt và tập train mới.

## Bảng từng mã lỗi

| Mã | Kết quả thực nghiệm | Nguyên nhân | Hướng xử lý / còn mở |
|---|---|---|---|
| **C-01** | **OPEN_NOT_VERIFIED**: khác biệt A2A/A2G xác nhận. GCS ở z=0, anten +0; UAV z=100m. NLoS UavNetSim A2A d_max = **70.9238m** @0.1W và **44.6792m** @0.025W, dưới độ cao tối thiểu. | `_compute_channel_gain_v67_lane` dùng chung công thức `G0_1M/d^3 * 0.0630957` cho NLoS UAV-UAV lẫn UAV-GCS. | **Chưa tự thay** bằng “Al-Hourani +20dB” vì còn thiếu xác nhận băng tần, tham số môi trường LoS và tổn hao, địa hình/roof. Cần A2G opt-in có nguồn hiệu chuẩn, so PDR có kiểm soát. Giữ A2A UavNetSim cho đường benchmark. |
| **C-02** | **OPEN_NOT_VERIFIED**: nguồn upstream có `CHANNEL_SNAPSHOT_INTERVAL=100000` µs và `CHANNEL_SNAPSHOT_DISPLACEMENT=1.0` m, còn V395 `source_dynamic_phy_v330=False` và gain cố định trong tick 1s. | V330 10ms source snapshots hiện cấm Neighbor82/3RF để tránh sai năng lượng/timing; chưa có đối chứng CPU với ba công suất learned. | **Không gỡ guard thiếu kiểm thử**. Cần liên kết PHY động với MAC non-atomic window và battery ledger, so 100ms/1m ở event times. Sau khi CPU parity và 4 reward runs, mới thử CUDA. |
| **C-03** | **NOT_A_DEFECT_OR_NOT_APPLICABLE** ở MAC mode-2. Đã sửa chuỗi mô tả sai trong `v311_uavnetsim_single_source.py`, RED->GREEN. | Đánh giá SINR từng frame chồng lấp được làm để khớp UavNetSim, không dùng RX lock/capture kiểu mode0/1. Cờ capture được quảng bá nhưng không có hiệu lực trong mode2. | Không tự ép receiver-lock vì làm thay đổi phương pháp nguồn. Giữ các thử nghiệm capture opt-in là ablation riêng. |
| **C-04** | **OPEN_NOT_VERIFIED**: khi route_mode2 `rx_decoded_airtime_us` đếm *RF channel-busy union* ≥CCA, không phải số frame giải mã. Với PHY V395, ngưỡng SNR là **−87.5758 dBm** còn CCA **−82 dBm**, chênh **5.5758 dB**. | Tên field đánh lừa và tín hiệu decode dưới CCA có thể không được tính RX-energy. `tests/test_v384_rx_union_energy.py` xác nhận chủ đích giữ năng lượng nghe trên frame không decode. | Chưa thay công thức năng lượng để tránh làm sai radio RX/idle và so sánh baseline; phải tách bộ đếm PHY decoded vs busy union và kiểm tra năng lượng thấp hơn CCA. |
| **B-02** | **NOT_A_DEFECT_OR_NOT_APPLICABLE** cho baseline hiện tại: `ds_aoi_eta=0`, `w_blackout_aoi_v395=0.0` đúng chủ đích người dùng. | Audit đề nghị bật reward/đưa dwell AoI vào obs, khiến thay reward/ABI; không phải bắt buộc khi áp dụng Xue chỉ cho blackout/buffering. | **Không bật AoI reward, không mở eta, không đổi 91D observation**. Lỗi công thức reward khi ablation opt-in chưa được thử, không được khẳng định đã sửa. |
| **B-05** | **PARTIAL_CPU_TESTED**: RED xác nhận `gain=0`/`radio_alive=1`, mỗi UAV phát **656 µs** HELLO với 14 HELLO mới sau bước. Sau sửa: 3 CPU tests PASS (no RF TX while blacked out, exit recovery, 1s pending/queued TTL protection); 91 focused and 285 selected broad CPU regressions PASS. | Blackout chỉ áp gain0, trong khi MAC scheduling/HELLO timers không nhìn thấy blackout. Bản vá đầu gây 4096-event overflow vì bỏ sót DSDV waiting-list poll (đã sửa); sau đó RED thấy TTL vẫn hết hạn (đã sửa gia hạn deadline). | Thêm `radio_in_blackout_v396` độc lập với pin; cập nhật theo hình học RF; MAC Neighbor82 suspend HELLO, TX, ACK sidecars; tịnh tiến các timers; gia hạn q/pending TTL cho UAV blackout. **Còn mở**: data đang truyền dở, nhiều môi trường/đợt blackout đan xen, GPU parity và tính năng lượng chi tiết. DSDV upstream vẫn không thay đổi hành vi. |
| **B-04 / E-10** | **PARTIAL_CPU_TESTED**: YAML gốc V336 `sum/peer off` nhưng runtime V395 là `zhang_max/peer+mule on`, 3 regression tests PASS; báo cáo manifest xác nhận khác biệt. | Factory V395 kế thừa `from_yaml(V336)` rồi replace nhiều tham số, không có YAML hiệu lực riêng. | Giữ file V336 và SHA bất biến, thêm `production_v395_neighbor82_effective_contract.yaml` làm hợp đồng khoa học tường minh: MAX fusion, 0.1W, eta=0, C3 true, HELLO82, peer/mule. Factory và manifest **fail-closed khi lệch**. Chưa thay toàn bộ loader thành 1 YAML duy nhất, vì như vậy làm mất hợp đồng V336 và cần đối chứng mọi tham số. |

## RED/GREEN theo log thật

- `V395_B05_BLACKOUT_MAC_BEFORE_20261213.log`: real Warp CPU `GAIN_ALL_ZERO=True`, `RADIO_ALIVE=[1...1]`, 14 HELLO mới, 656 µs/6 UAV.
- `V395_B05_BLACKOUT_MAC_CPU_RED_BEFORE_20261213.log`: **2 FAIL**; `V395_B05_BLACKOUT_MAC_CPU_FIRST_PATCH_20261213.log`: **1 FAIL, 1 PASS** (HEAP overflow); `V395_B05_BLACKOUT_MAC_CPU_SECOND_PATCH_20261213.log`: **2 PASS** sau khi sửa poll.
- `V395_B05_TTL_RED_BEFORE_20261213.log`: **1 FAIL** (pending TTL không tự giãn); `V395_B05_BLACKOUT_MAC_TTL_CPU_GREEN_20261213.log`: **3 PASS** sau fix TTL.
- `V395_B05_BLACKOUT_REGRESSION_FOCUSED_CPU_20261213.log`: **91 PASS**.
- `V395_C03_B04_E10_CONFIG_CPU_RED_BEFORE_20261213.log`: **2 FAIL, 1 PASS**; `V395_C03_B04_E10_CONFIG_CPU_GREEN_20261213.log`: **3 PASS**.
- `V395_NETWORK_BLACKOUT_BROAD_CPU_20261213.log`: **285 PASS, 8 SKIP**, 0 FAIL (selected suite). Smoke MATD3/MASAC × Zhang/GCS: **4 EXIT=0** với 2 env × 8 outer steps, 6 updates mỗi run. **Không phải minh chứng hội tụ**.
- `V395_NETWORK_BLACKOUT_UAVNETSIM_SOURCE_PARITY_20261213.log`: 7 FAIL/42 PASS, **đúng 7 FAIL** trùng với mã gốc `ba22e59` (`V395_SOURCE_PARITY_V316_PRISTINE_ba22e59.log`), do so khớp vi giây nguồn SimPy; vẫn **chưa sửa**.
- `V395_C01_C02_C03_C04_B02_CPU_CAUSAL_DIAGNOSTICS_20261213.log`: numerical inspection source pin, thresholds 70.92/44.68m, 100ms/1m, SNR-CCA gap 5.576dB, AoI=0, effective config checksum.

## Kết quả cuối về 72 issue IDs gốc

**15 FIXED_CPU_TESTED**, **7 PARTIAL_CPU_TESTED**, **1 PATCHED_GPU_UNVERIFIED**, **30 OPEN_NOT_VERIFIED**, **12 NOT_ACTIVE_OR_ABLATION_UNVERIFIED**, **7 NOT_A_DEFECT_OR_NOT_APPLICABLE**. Tổng 72. Mọi partial tiếp tục mở cổng CUDA hoặc semantic proof; không cộng vào 15 sửa sạch CPU.

## Những điểm bảo vệ cố ý

- Không thay mô hình A2A bằng A2G tự sáng tác. Tài liệu A2G cho thấy LoS có thể là hàm góc ngẩng, môi trường và các bù suy hao; cần tham số hiệu chuẩn, tham khảo: https://www.mdpi.com/1424-8220/23/10/4775 và https://www.mdpi.com/2504-446X/7/7/423 .
- `C-02` source pin: `third_party/UavNetSim/phy/sionna_rt.py::_is_stale` & `utils/config.py`, không suy ra mọi phương thức PHY của source đều bắt buộc có cùng chính sách; thuộc bộ snapshot mode.
- `B-05`: các timer source MAC có thể tạo overflow khi ẩn một loại event mà không tiến thời gian; các đường retry/drop, sidecar và TTL phải được xem như một hệ thống, không được chỉ set `radio_alive=0` vì đó là “pin chết” và sẽ ảnh hưởng energy/collision KPI.
- `B-04`: YAML V336 bị khóa SHA, config V395 mới chỉ là **active scientific contract**, loader vẫn khởi tạo V336 rồi replace có kiểm tra; chưa thể gắn nhãn “single source of truth 100%”.
- `B-02`: tuyệt đối **không bật η AoI** và không đưa thêm reward trái yêu cầu người dùng.

## Cách chạy lại CPU/GPU

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python -m pytest -q tests/test_v395_b05_blackout_mac_suspend.py tests/test_v395_c03_b04_e10_explicit_effective_config.py
python -m pytest -q tests/test_v384_rx_union_energy.py tests/test_v394_domain3_phy.py tests/test_v315_dsdv_event_parity.py
# Chỉ trên Clore GPU thật, sau khi CPU clean:
nvidia-smi
python -m pytest -q -rs tests/test_v395_cuda_stream_fp32_acceptance.py
```

**GPU Clore lần này:** connector báo `UNAVAILABLE: Connection failed`; chưa có CUDA stream test, T4 throughput, CPU/CUDA PHY parity, full 100ms/1m moving-PHY profile, hoặc train hội tụ. Không commit/push vào main, không thay working tree V395 nguồn gốc.
