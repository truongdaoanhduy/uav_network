# Giới thiệu dự án UAV Network từ con số 0

> Đọc trên commit V399R1/MATD3–MASAC của nhánh đã sao lưu ngày 12-12-2026. Đây là bản giải thích để người mới đọc được code; nó không phải tài liệu chứng nhận hệ thống đã huấn luyện hội tụ hay có thể điều khiển UAV thật.

## 1. Dự án muốn giải quyết bài toán gì?

Hãy tưởng tượng có **sáu máy bay không người lái (UAV)** bay tìm các mục tiêu trong một khu vực có tòa nhà, vùng mất sóng và giới hạn năng lượng. Chúng không thể chỉ nhìn thấy mục tiêu rồi báo là đã hoàn thành: **thông tin quan sát cần đến được trạm điều khiển mặt đất (GCS)** bằng mạng vô tuyến có trễ, nhiễu, tranh chấp kênh và gói tin có thể mất.

Dự án nghiên cứu cách cho mỗi UAV học lựa chọn hành động để đồng thời:
- Di chuyển và quan sát khu vực có ích, tránh điều kiện nguy hiểm;
- Tích lũy bằng chứng về mục tiêu từ cảm biến, ước lượng mức tin cậy và độ mới của thông tin;
- Chọn liên kết truyền dữ liệu, mức công suất và cách đưa thông tin về GCS;
- Cân bằng mục tiêu tìm kiếm, truyền thành công và tiêu thụ pin.

Đây là **mô phỏng nghiên cứu**, sử dụng Python, PyTorch và NVIDIA Warp; repo không phải hệ điều khiển flight controller, không phải firmware, không mô tả đã triển khai trên UAV thật.

## 2. Bảy khái niệm cần biết

**UAV**: máy bay thực hiện cảm biến, di chuyển và có radio. **GCS**: trạm mặt đất nhận thông tin. **World/environment**: chương trình mô phỏng toàn bộ bản đồ, vật lý, thời gian, cảm biến, radio và reward; một `step()` làm thế giới tiến thêm một bước. **Actor/policy**: mạng neuron quyết định hành động của từng UAV từ những gì nó quan sát được. **Critic/Q-network**: mạng đánh giá chất lượng hành động, giúp actor học qua reward. **Replay buffer**: kho lưu `(obs, action, reward, next_obs, done)` để lấy minibatch huấn luyện. **Baseline**: một thuật toán/cấu hình làm mốc đối chứng; không có nghĩa “kết quả tối ưu”.

Các thuật ngữ khác:
- **Dempster–Shafer (DS)**: gộp chứng cứ, giữ mức tin tưởng đúng/sai và độ bất định; khác việc trực tiếp dùng tọa độ mục tiêu thật trong actor.
- **AoI / Age of Information**: thời gian từ lúc thông tin được tạo tới thời điểm quan sát/nhận; thông tin càng cũ càng kém giá trị trong một số mục tiêu.
- **HELLO**: gói liên lạc để phát hiện hàng xóm/kết nối; **DATA**: gói mang bằng chứng; **ACK**: xác nhận gói.
- **PHY/MAC**: tầng tín hiệu vô tuyến và quy tắc truy cập kênh; **CSMA/CA** là cơ chế chờ/giảm va chạm; **DSDV** là cơ chế định tuyến lịch sử, còn profile Neighbor82 dùng lựa chọn hop trực tiếp theo policy.
- **CTDE**: khi train, critic có thể xét nhiều UAV; khi dùng policy, actor vẫn phải ra quyết định bằng observation hợp lệ của riêng UAV.
- **Tanh saturation**: action gần `-1` hoặc `+1` khiến đạo hàm Tanh nhỏ; cần xem theo từng action và chất lượng nhiệm vụ chứ không chỉ tỷ lệ toàn mạng.

## 3. Một ví dụ cụ thể: một bước mô phỏng

1. World tạo observation riêng cho sáu UAV: trạng thái cục bộ, thông tin radio/cảm biến và masks.
2. Actor của mỗi UAV chọn hai lệnh **Move X/Y**, hai mức công suất **HELLO/DATA**, và một quyết định routing.
3. Adapter chuyển lệnh học được thành số liệu mà World hiểu: chuyển động, công suất truyền, destination và masks.
4. World cập nhật vị trí, pin, những vùng cảm biến quan sát được và thông tin DS.
5. MAC/PHY xử lý gói tin đã gửi, chờ truy cập kênh, ACK, retry, TTL; một phần thông tin có thể đến GCS hoặc không.
6. World trả reward, trạng thái kế và thông tin đo lường; replay lưu transition.
7. Learner cập nhật critic và actor từ nhiều transition; sau đó vòng lặp tiếp tục.

**Tìm thấy mục tiêu không tự động đồng nghĩa GCS đã nhận chứng cứ.** Đây chính là lý do dự án kết hợp tìm kiếm, xử lý bằng chứng và truyền thông thay vì chỉ giải bài toán bay đến điểm.

## 4. Cấu trúc repository

| Nơi đọc | Nội dung |
|---|---|
| `research/zhang_xue/src/zhang_xue/environment/` | Môi trường CPU làm tham chiếu: observation, chuyển trạng thái, coverage, AoI. |
| `research/zhang_xue/src/zhang_xue/belief/` | Tính toán Dempster–Shafer và aging của chứng cứ. |
| `research/zhang_xue/src/zhang_xue/sensing/` | Cảm biến, FoV và random sampling. |
| `research/zhang_xue/src/zhang_xue/mobility/` | Chuyển động, pin, safety và năng lượng. |
| `research/zhang_xue/src/zhang_xue/communication/` | Mạng packet-level, channel, scheduler, ACK và routing. |
| `research/zhang_xue/src/zhang_xue/gpu/` | World vectorized và kernel NVIDIA Warp. Tên thư mục `gpu` không có nghĩa mọi nhánh đã chạy GPU thành công. |
| `scripts/gpu/` | Script tạo World, train/evaluation và thí nghiệm/kiểm toán từng đời. |
| `uav_network/algorithms/` | Learner lớn, legacy variants, model/optimizer/replay/checkpoint. |
| **`baselines/matd3_masac/`** | **Bộ baseline nhỏ, mới và dễ học nhất**: MATD3/MASAC, config, tests, World adapter, diagnostics. |
| `baselines_clean/` | Bốn implementation canonical/fast/flash và pipeline GPU research khác bộ nhỏ. |
| `tests/`, `docs/`, `audit/`, `reports/` | Hợp đồng, regression, lịch sử nghiên cứu và chứng cứ; **không** lấy tất cả README Vxxx làm defaults hiện tại. |

Repo có hàng nghìn file vì giữ nhiều đời mã nguồn, phép thử và tài liệu truy nguyên. Mã số `V254`, `V313`, `V365`, `V399R1` chỉ những nhánh/cấu hình và thời điểm phát triển khác nhau; không có một bộ tham số chung cho mọi con số này.

## 5. Vì sao có MATD3 và MASAC?

Đây là **hai cách cho UAV học policy**. Cả hai dùng actor để ra action và critic để học từ kết quả. MATD3 sử dụng actor deterministic, twin-Q và lịch cập nhật trễ. MASAC dùng policy stochastic có entropy để hỗ trợ khám phá. Cả hai được thử trong gói mới, nhưng **không thể kết luận thuật toán nào hơn chỉ từ một seed và vài trăm updates**.

Sự khác biệt cụ thể và code đối chiếu paper:
- `baselines/matd3_masac/SOURCE_MAP.md`
- `baselines/matd3_masac/src/uav_baselines/matd3.py`
- `baselines/matd3_masac/src/uav_baselines/masac.py`
- `baselines/matd3_masac/src/uav_baselines/networks.py`

## 6. Đọc luồng nào là mới nhất?

**Luồng đã thử gần nhất:** `docs/START_HERE_LATEST_FLOW_V399R1_VI.md`, chạy `baselines/matd3_masac/src/uav_baselines/run_world.py` trên CPU World V399R1 với seed44 và các cấu hình JSON A0–A8. Đây là bộ thí nghiệm **về activation, normalization và tanh saturation**, chưa phải production launcher chạy 20.000 episodes.

**Luồng trong `main` lịch sử trước khi cập nhật:** README lúc đó nói về V254 scenario và V255 MATD3 actor hidden-BN, khác config World V399R1. Các script `scripts/gpu/train_fullflow.py` thuộc profile V313, cũng khác protocol seed44 vừa nêu. Không gộp bảng so sánh từ những profile này mà không xác định môi trường và action mapping tương ứng.

## 7. Học repo theo đúng thứ tự

1. Đọc tài liệu này và `docs/START_HERE_LATEST_FLOW_V399R1_VI.md`.
2. Đọc `baselines/matd3_masac/README_CPU_VI.md`, sau đó xem file `configs/matd3_vanilla.json`.
3. Xem `networks.py` → `matd3.py` → `masac.py` → `replay.py`.
4. Xem `world_adapter.py` rồi `scripts/gpu/one_hop_world_v365.py`.
5. Xem `environment/`, `communication/` và các kernel khi cần hiểu chi tiết vật lý/mạng.
6. Chạy `python -m pytest -q` của **gói baseline** trong venv CPU; chạy World một seed với output ngoài Git và đọc `RESULT.json`.
7. Chỉ khi đã hiểu protocol, đọc reports V397/V398/V399R1 và thử cấu hình mới; không tự thay production defaults hoặc chuyển World sang CUDA mà coi như tương đương.

## 8. Trạng thái thực tế: điều gì chưa hoàn thành?

- Full repository không đạt toàn bộ tests (báo cáo V399R1 ghi 179 failure elements / 174 test identities còn mở).
- Phép chạy một seed trên CPU chưa đủ để chứng minh hội tụ, tổng quát hóa, hay policy tốt nhất.
- Chưa xác minh full CUDA World smoke thành công trong báo cáo này.
- Chưa có đủ bằng chứng GPU online repeatability và đa seed để kết luận thống kê.
- Checkpoint, replay arrays và raw log mới được giữ ngoài Git; GitHub chứa source, cấu hình, tests và báo cáo tóm tắt.

### Trích nguồn trực tiếp trong repository

`README.md`; `baselines/matd3_masac/SOURCE_MAP.md`; `baselines/matd3_masac/REPORT_ACTIVATION_OBSNORM_VI.md`; `research/zhang_xue/src/zhang_xue/environment/core.py`; `research/zhang_xue/src/zhang_xue/communication/network.py`; `scripts/gpu/one_hop_world_v365.py`; `docs/releases/v399r1/reports/BAO_CAO_KIEM_CHUNG_V399R1_VI.md`.
