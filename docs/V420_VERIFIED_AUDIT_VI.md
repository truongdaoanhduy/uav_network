# V420 — xác minh độc lập kiểm toán V419 và sửa lỗi gốc

Cơ sở là V419 mới nhất `2ab423f`, bao gồm Actor150, Top20 và W&B ba phần. Nhánh sửa là `fix/v420-validated-audit-20261216`. Các sửa C/D/E đang dở từ phiên trước được giữ lại và kiểm thử lại; không được coi lời kết luận trong ZIP là bằng chứng chạy thật.

## Hợp đồng khoa học giữ nguyên

MATD3/MASAC; seed 44; Actor91D; 5 hành động liên tục gồm XY và ba công suất HELLO/DATA/ACK được học độc lập, tối đa 0.1 W mỗi đầu; eta=0; vị trí cố định trong tick PHY 1 giây; Zhang/C3; PDR tại cutoff và số gói chưa ngã ngũ, không có pha drain. Không dùng FastMATD3/FlashMASAC. V420 giữ nguyên `profile` của khóa V419.

## Sửa kịch bản và mạng

- A01: bỏ bản sao live-TP không có nơi đọc; cache DS vẫn được chia sẻ; giữ `ever_tp` để chống thưởng lặp.
- A02/A06: phát hiện cắt phần trong tòa nhà khi xuất phát ở biên; tiếp tuyến và đi ra ngoài không bị phạt giả. Giữ hồi quy RTB-01.
- A03: lần gọi có mask đầu tiên khởi tạo đúng DS chưa biết và tuổi peer vắng mặt cho lane chưa chọn.
- A04/A05: cho phép nhánh dự trữ năng lượng CPU đã triển khai; tuân thủ cờ TP unlatch.
- A07: cảm biến và tuổi blackout dùng pin sau chuyển động; world bị chặn sau bước không tiếp tục tính.
- A08/A09: sửa mô tả padding peer, bỏ helper chuyển động không có nơi gọi.
- B01: DSDV cũng kiểm tra lại poll CCA ở biên tick, giữ lưới slot 20 microsecond. Giữ hồi quy RTB-02.
- B02: registry retry và reset bao phủ mọi radio, kể cả gói do GCS phát trong benchmark.
- B03/B04: ACK mới không gộp vào active ACK; ưu tiên ACK không đẩy mất DATA đang tranh chấp ở vị trí không phải đầu hàng đợi. Truyền ID gói đang tranh chấp qua tham số scalar tùy chọn; giữ nguyên kiểu array view và giao diện gọi lịch sử.
- B06: CPU tham chiếu nhận đúng kênh 1/6/11; CCA dùng kênh gói đang chờ.
- B07: wrapper moving PHY tùy chọn dùng grid và kích thước cell được cung cấp; mặc định mission vẫn 20x20 và 50 m/cell.
- B10/D02: fallback NumPy tính đúng cohort đang còn custody; delay/hops/routing load dùng tổng số gói đến GCS tương ứng tử số.
- B11: CPU dùng miền bản đồ đóng [0,L] và clamp cell giống GPU ở đúng biên trên. Không đổi hành vi GPU.

## Các kết luận trong ZIP cần hiệu chỉnh

- B05: đề xuất kéo dài grace của DATA đã bị loại trái hợp đồng V418 và kiểm thử `test_v418_pending_grace_blackout.py`. Chỉ DATA còn custody được kéo TTL; ACK grace của gói đã bỏ vẫn hết hạn sau tối đa 500 ms. Không áp dụng bản vá gây tái sinh này.
- B08: wrapper V319 không có tham số `decode_th` để bị đánh rơi. Đây là API tương thích lịch sử với ngưỡng CCA; luồng hiện tại gọi V384 trực tiếp và truyền ngưỡng decode. Không thay ý nghĩa mặc định của API lịch sử.
- B09: nhánh blackout chỉ mở cho Neighbor82, tức route_mode=2. Handler gọi cách abort rồi `suspend_ack_wait_v399` thu dọn cả hai chế độ wait. Mất ngữ cảnh invalidation route_mode=0 mà báo cáo nêu không thể xảy ra qua constructor được hỗ trợ. Kiểm thử cả coupled/decoupled giữ đúng cleanup và số drop; không đổi thuật toán vì một tổ hợp cờ không hợp lệ.
- C01: khác CUDA major ở hai wheel không tự chứng minh lỗi ABI. Cặp pin thực tế đã chạy interop CUDA và training trên driver đang dùng. Giữ pin, ghi phiên bản và kiểm thử; không nâng toàn bộ dependency theo suy đoán.
- C02/E20: kiểm tra nội dung repository thực tế; thư mục requirements có trên bản mới nhất. Sửa setup/PYTHONPATH và bổ sung dependency tracking ở profile extras, không yêu cầu tracking cho cài CPU tối thiểu.
- C07: replay đang dùng của baseline là FP32. Replay FP16 lịch sử không được đưa trở lại luồng hiện tại; nhánh legacy nhận kiểm tra finite và fail trước khi overflow.
- E12/E19: seed 44, hai thuật toán và chế độ single_gpu là quyết định của người dùng. Nhánh dual-seed không được âm thầm bỏ resume/cờ V419; tổ hợp không hỗ trợ phải từ chối rõ ràng.

## Training và chẩn đoán

Các bản vá C/D/E bao gồm optimizer clock theo thiết bị khi resume, preflight checkpoint trước mutation, mẫu số loss theo agent còn sống, tách RF đúng số đầu, target rời rạc MATD3 xác định, Jacobian RF của MASAC, seed bank evaluation kiểm tra được, phục hồi journal/bank khi ghi dở và chụp trạng thái bank cho checkpoint trước finalize.

`training_diagnostics.jsonl` lưu critic/actor loss với đúng số lần actor cập nhật, Q/target Q, entropy/alpha, grad norm/TD error, saturation, công suất RF, reward thành phần, năng lượng, MAC và chênh lệch local/GCS. Giữ ranh giới `Training/`, `Evaluation/`, `Test/`. Khi tracking lỗi mạng, dữ liệu còn ở local và trạng thái không được nhận nhầm là đã giao thành công.

Journal có khóa, xoay shard bất biến `.jsonl.zst`, bảng `.parquet` và hash. HF upload theo lô vào dataset riêng tư, có backoff và xác minh tải xuống; không nén/xóa nhật ký trước khi có recovery intent. Raw log và lịch sử checkpoint không chứa khóa dịch vụ.

## Kiểm chứng và chạy lại

Khóa V419/V418/V417 không thay byte. V420 có khóa mới và verifier chỉ đọc:

```bash
python scripts/maintenance/verify_scenario_lock_v420.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
python scripts/maintenance/run_full_regression_v417.py --output /tmp/v420-full-cpu
python scripts/maintenance/run_baseline_regression_v420.py --output /tmp/v420-active-cuda
```

Dùng môi trường pin trong requirements; extras cho W&B/HF/nén. Chạy toàn repository theo shard để thu tất cả failure và tránh giữ mọi allocation CUDA trong một process. Số lượng PASS/SKIP cuối cùng và lệnh training/resume nằm trong gói bằng chứng bên ngoài Git; không thay số đo cũ bằng một tuyên bố thành công mới.

## Sửa thêm sau review độc lập

Review cuối phát hiện bốn lỗi phục hồi/telemetry có bằng chứng: resume Fig10 quên đọc shard nén; thay lịch sử journal có cửa sổ crash sau khi di chuyển shard; offset W&B bỏ qua điểm SDK đã nhận nhưng chưa finish; Top20 kiểm tra metadata sau khi ghi file. Từng lỗi có test RED → GREEN. Journal dùng intent có hash và recovery trước mọi thao tác; checkpoint Top20 được kiểm tra chỉ đọc trước cả learner và file mutation. W&B ghi trạng thái delivery_pending trước init, fork run và phát lại scalar nếu lần trước crash hoặc finish lỗi.

Một lỗi đơn vị RF được nâng mức ưu tiên: action chuẩn hóa [-1,1] từng mang tên watt. Log hiện giải mã qua cùng khoảng vật lý của config, sau cap/fixed mapping; ba đầu vẫn học với cap 0.1 W.

Các assertion lịch sử được cập nhật có lý do, không xfail/skip để che lỗi: TP unlatch=False phải giữ latch; UAV đã cạn pin không cảm biến sau motion; đúng biên trên thuộc bản đồ đóng như GPU; registry radio có GCS nên phép đo layout thay đổi. Test VRAM cũ 1.43–1.45 GiB là ngưỡng V395 đã lỗi thời, được thay bằng tổng backing array thực tế (1,546,601 byte/env, Q200, bao gồm bảng 7x7). Đây vẫn là ước lượng layout, không được gọi là VRAM đo trên CUDA.

## Chốt kiểm chứng 16-12-2026

- CPU toàn kho: **4652 PASS, 389 SKIP**, không failure/error (5041 mục JUnit, có subtest runtime; 4733 node được collect).
- CUDA active baseline: **1135 PASS, 2 SKIP**, không failure/error, gồm hai kiểm tra 1024 world.
- MATD3/MASAC E1024 CUDA: state learner và optimizer sau chạy liên tục tới bước 6 khớp từng tensor với bước 4 rồi resume tới 6; output cũ giữ nguyên. Đây là smoke horizon3, không phải bằng chứng hội tụ hay production Actor150/Val100/Test1000 horizon1000.
- 1940 file mã/cấu hình/dependency khớp SHA256 giữa CPU và GPU. Bộ dữ liệu báo cáo lịch sử không cần sao chép lên GPU.
- Bảng kết luận 73 mục được bàn giao bên ngoài Git: có cả sửa thật, mã/tài liệu dư, telemetry, legacy và đề xuất không áp dụng. Không đếm thành 73 lỗi khoa học độc lập.
- Người dùng đã duyệt upload telemetry mới: W&B có đủ bước 2/4/6 cho cả hai thuật toán và mọi scalar khớp log cục bộ; 18 tệp HF riêng tư được tải lại khớp SHA256. Không gửi mã, trọng số, checkpoint hoặc khóa. Biên nhận ở gói bằng chứng ngoài Git.
- Nhánh sửa được lưu cục bộ; không push/merge GitHub trong lượt này.

## Khép lỗi worker lúc bàn giao

Phát hiện thêm: close đến trong một lượt nén thường có thể khiến worker thoát trước force flush. Test điều khiển thời điểm đã RED trước vá. Vòng worker hiện chụp trạng thái closing một lần, dùng chung cho force và điều kiện thoát, bảo đảm có lượt nén cuối. Nhóm logging đạt 14 PASS trên Vast và 12 PASS trên CPU pin; sau đó đã chạy lại toàn bộ CPU/CUDA với các số liệu cuối ở trên. Training/resume E1024 được chạy lại trên mã có sửa này, có assertion cả ba journal đã nén xong.

ZIP người dùng gửi bổ sung trùng SHA256 với bản trên Sandbox (d61618cc7fcaf6bd1ecf56265e8774279847b2cbd92792be52618d0ff04afda4). Hai PDF Zhang 2024 và Xue 2026 đã được đọc đối chiếu; không đổi baseline theo thuật toán/tham số thí nghiệm riêng của bài báo.
