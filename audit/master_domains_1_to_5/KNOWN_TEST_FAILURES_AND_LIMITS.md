# Hiện trạng kiểm thử và lỗi lịch sử — không được ẩn khi báo cáo

## Bộ được xác minh

- D1 targeted suite `audit/domain1/FINAL_DOMAIN1_CPU_REGRESSIONS.log`: 347 passed, 4 skipped, 140 subtests.
- D2 và D3 có mỗi domain targeted regression logs/CPU source; chi tiết trong báo cáo từng miền.
- D4 integrated `audit/domain4/FINAL_D1_D2_D3_D4_CPU_REGRESSIONS.log`: 388 passed + 143 subtests.
- D5 integrated `audit/domain5/FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log`: 412 passed + 143 subtests, 0 fail. **Đây là tập được chọn**, không phải toàn repo.
- Neighbor82 smoke `audit/domain5/D5_REAL_NEIGHBOR82_18_STEP.log`: 18 steps, 102 DATA/GCS, 102 E2E ACK, 0 overflow.

## Những lỗi / khoảng trống vẫn hiện diện ở phạm vi kiểm thử khác

- D5 secondary extended `audit/domain5/D5_SECONDARY_CPU_REGRESSIONS.log`: 130 pass, 1 fail `tests/test_v386_w5_uq88_count_reward.py::test_uq88_stored_256_represents_one_evidence_not_256_observations` vì `UQ8.8 mode requires positive ds_aoi_eta`; không được ghi là full PASS.
- D4 full-repo collection có các test lịch sử ngoài đường CPU chọn lọc: V101 AST string assertion, V300 audit thiếu historical Git object f45ade, V386 UQ8.8 configuration, V387 reward/discovery, V388 GCS guards/swept collision. Xem `audit/domain4/FULL_CPU_REGRESSION_FIRST.log` và `audit/domain4/V38_V39_RESEARCH_CPU_*.log`. Một số V387/V388 đã được cập nhật trong D5 thành test đúng hợp đồng mới; **không mặc định tất cả historical tests còn fail**.
- D5 đã giải quyết GCS reward-once, test mẫu ngưỡng C3 yêu cầu truth+GCS, test swept ABI chuyển 14→13 argument và truyền previous XY, test TX union/funded listen. Các thay đổi có bình luận chi tiết ngay trong `tests/test_v38*.py`; hồi quy rộng chưa chạy từ đầu tới cuối.
- Chưa chạy 1.000 steps × nhiều seed trên GPU, 1M replay transitions, OOM, CUDA parity hoặc UavNetSim packet trace exhaustive.

## Điều kiện để kết luận đủ an toàn trên GPU

1. Có CUDA driver và Warp GPU chạy thật; đo parity `kernel`/host snapshots, race per-world overflow, ACK sidecar scheduling.
2. Chạy bộ full-repository có phân loại lỗi legacy vs lỗi active cùng checkpoint seed.
3. Vượt stress nhiều world/ACK và nhiều seed/horizon dài, kiểm tra PDR, energy conservation, DS/AoI và reward once.
4. Nếu muốn thay đổi fixed topology/timebase, tạo kịch bản/version schema mới trước khi benchmark, không thay âm thầm V394.
