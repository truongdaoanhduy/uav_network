# V415 — đóng lỗi CCA event-budget của baseline (14/12/2026)

## Phạm vi được xác nhận

**Chỉ baseline MATD3/MASAC Neighbor82 hiện tại:** 6 UAV + GCS, 91D, 5 action liên tục (XY + HELLO/DATA/ACK power), 8 action rời rạc, RF [0,025; 0,1] W, 1 seed 44, eta=0, Zhang MAX, PHY giữ nguyên vị trí UAV trong mỗi tick 1 s. Kịch bản 15 target, 10 building, 3 blackout; mặc định GCS C3 strict, no-shield (soft safety), horizon khoa học tối đa 1.000 tick. Các bài GPU 256 bước dùng horizon 64 để kiểm thử luồng học, **không phải thí nghiệm hội tụ**.

- Worktree: `/home/aduy/Documents/NCKH/UAV_V414_AUDIT_REVALIDATION_20261214`.
- Nhánh sửa riêng: `fix/v415-masac-cca-event-budget-20261214`, tách từ V415 `ebfb6a0`.
- **Không thay đổi** `/home/aduy/Documents/NCKH/uav_network` (vẫn V413) hoặc `fix/v415-baseline-closure-20261214` cũ. Chưa push GitHub, chưa merge main.

## Vì sao baseline từng lỗi dù 714 test GPU đã PASS?

MASAC ở lượt 256 bước trước dừng tại **outer step 241, world 5**. Dữ liệu `MASAC_PRE_FIX_FAILURE_DETAILS.json` xác nhận MAC `overflow=1`; obs, action, reward và tham số mô hình được kiểm tra đều finite. Snapshot `MASAC_PRE_FIX_WORLD_STATE.json`: `now=48646659 us`, `event_count=47629` tích lũy, nhiều radio đang TX/retry với CCA listen polls.

Ngân sách mặc định của mỗi tick là **4.096 event**; khi TX đang chiếm kênh, thăm dò lại mỗi slot 20 µs có thể tạo hàng nghìn event không làm thay đổi quyết định MAC. Một ca CPU mới tái hiện overflow với kênh bận 150 ms; trước sửa FAIL, sau sửa PASS.

**Bản vá** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`: lúc kiểm tra CCA thấy busy, tính thời điểm sớm nhất một transmission/PHY ACK đang hoạt động có thể kết thúc và hẹn poll tại **slot cũ đầu tiên không sớm hơn** thời điểm ấy. Nếu có sự kiện TX hoàn tất sớm hơn, mốc này cũng được bảo toàn. Khi không xác định được thời điểm giải phóng kênh, tiếp tục thăm dò theo slot như cũ. Vì PHY giữ vị trí trong tick, các lần poll chắc chắn vẫn bận có thể bỏ qua. **Không thay đổi ngân sách 4.096**, guard overflow, ACK head học, power cap, observation, reward hoặc replay.

Lần cài đầu thêm `wp.ref[NetworkBuffersV67]`, làm số ref site tăng từ 16 lên 17, khiến 2 test ABI V411 FAIL. Đã sửa thành helper nhận 4 array trực tiếp; số ref giữ **16**, test ABI PASS. Không sửa kỳ vọng test để che failure.

Test mới: `tests/test_v415_busy_cca_poll_coalescing.py`: (a) dài hạn kênh bận không làm cạn 4096 event; (b) mốc poll đúng lưới slot, DIFS chỉ khởi động khi kênh rảnh; mỗi test chạy CPU/CUDA. Danh sách hỗ trợ `tests/active_baseline_v415.json` tăng **147 → 148 tệp**.

## Bằng chứng kiểm chứng cuối

| Hạng mục | Kết quả đã quan sát |
|---|---|
| CPU, toàn bộ 148 test files | **620 PASS, 0 FAIL, 100 SKIP**, 720 test case (các test CUDA skip trên CPU) |
| GPU RTX 3060 12 GB, 148 test files | **718 PASS, 0 FAIL, 2 SKIP**, 720 test case, exit 0 |
| GPU focused new CCA + V415 CCA + V411 ABI | **11 PASS, 0 FAIL** |
| GPU cấp phát, CUDA scale, baseline 1.024 world | Cả ba nhóm chạy tiến trình riêng, **PASS** |
| MASAC seed 44, 8 world, horizon 64 | **256/256 outer steps, 2048 transitions, 240 optimizer updates**, exit 0, checkpoint/eval được tạo |
| MATD3 seed 44, 8 world, horizon 64 | **256/256 outer steps, 2048 transitions, 240 optimizer updates**, exit 0, checkpoint/eval được tạo |
| Manifest nguồn | `scripts/maintenance/verify_source_manifests.py --check`: 2 PASS trên Sandbox; source file cuối SHA256 `232b085a9d29a787f5ab11e05e33044e9d58c3d147adbeff2ef2ebd17f4cf8bd` |

Dữ liệu báo cáo: `audit_reports/v415_cca/BASELINE_CPU_FINAL.log`, `BASELINE_GPU_FINAL.log`, `GPU_CCA_FOCUSED.log`, `MASAC_FINAL_GPU_256.log`, `MATD3_FINAL_GPU_256.log`, cùng JSON manifest checkpoint, chi tiết lỗi gốc. Trên Vast: `/root/v414_evidence/V415_CCA_FINAL_GPU_FULL.xml` và hai thư mục checkpoint `/root/v414_evidence/V415_MASAC_CCA_FINAL_ABI_CHECKPOINT/`, `V415_MATD3_CCA_FINAL_ABI_CHECKPOINT/`.

## Kết quả policy **không** được đánh đồng với tính đúng của code

Bài evaluation rất nhỏ (2 world) sau 256 bước:
- MASAC: reward mean `-3035,56`, coverage `0,333`, matured PDR **164/168 = 97,62%**, collision-UAV events mean **138**.
- MATD3: reward mean `-3084,72`, coverage `0,100`, matured PDR **122/131 = 93,13%**, collision-UAV events mean **99,5**.

**Cả hai đều còn số sự kiện va chạm cao và chưa chứng minh hội tụ hoặc an toàn**. No-shield nghĩa là reward phạt mềm không cung cấp bảo đảm hard collision-free. Để công bố kết quả, cần huấn luyện đủ dài, kiểm định seed độc lập theo thiết kế khoa học được phép, báo cáo safety, reward, coverage, AoI/PDR, tanh saturation và đo tốc độ thực tế. Chưa chứng minh T4 sm75; GPU đã chạy là RTX3060.

## Ranh giới của việc 'hết lỗi'

Kết quả **0 FAIL áp dụng riêng bộ baseline được hỗ trợ**. Lượt `pytest` toàn repository trước bản sửa này vẫn ghi **284 FAIL, 4093 PASS, 329 SKIP** trên CPU vì chứa chế độ lịch sử, fixture SHA/sơ đồ actor/power/shield đã thay đổi và một số sai biệt mô phỏng chưa được đóng; **chưa chạy lại toàn repo trên mã cuối**. Không xóa/chuyển SKIP các bài đó để tạo 0 FAIL giả. Các chế độ cũ được bảo tồn nhưng không hỗ trợ như đã chốt.

Chưa tuyên bố tương đương tuyệt đối timing đa-hop với UavNetSim, không tuyên bố mọi phân bố traffic luôn dưới 4096 event/tick, và không suy ra không có race chỉ từ kết quả hiện tại. Nếu workload mới vượt budget, guard vẫn fail-closed trước replay/optimizer.

**Hướng dẫn hiện hành:** `docs/ACTIVE_BASELINE_V415_VI.md`. Chạy hồi quy từ repo root bằng `python scripts/maintenance/run_baseline_regression_v415.py --junitxml=/tmp/uav_v415_regression.xml`.
