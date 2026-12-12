# V394 D1–D5: FULL SOURCE + toàn bộ 111/111 lỗi + chứng cứ (CPU)

**Bắt đầu ở đây sau khi mở ZIP:**

- [`audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`](audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md): 111 lỗi, từ D1-01 đến D5-27, nguyên nhân, sửa/không sửa, giới hạn và bằng chứng.
- [`audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md`](audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md): 21 mục không CPU_PASS, giải thích từng trường hợp.
- [`audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.csv`](audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.csv): lọc/sắp xếp máy tính 111 mục.
- [`audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json`](audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json): file hash và đường dẫn log đã xác nhận.
- [`audit/master_domains_1_to_5/DESIGN_TRADEOFFS_FULL_ORIGINAL_SECTIONS.md`](audit/master_domains_1_to_5/DESIGN_TRADEOFFS_FULL_ORIGINAL_SECTIONS.md): mục chủ đích/rejected ngoài index 111.
- [`audit/master_domains_1_to_5/GIT_HISTORY_D1_TO_D5.json`](audit/master_domains_1_to_5/GIT_HISTORY_D1_TO_D5.json): lịch sử 5 commit miền.
- `audit/domain1/` ... `audit/domain5/`: toàn bộ báo cáo, kế hoạch sửa, patch và logs gốc từng miền.
- `scripts/`, `uav_network/`, `research/zhang_xue/`, `tests/`, `configs/`, `third_party/UavNetSim/`: full source và test.

**111 phát hiện gốc**: 90 CPU_PASS, 15 PARTIAL, 4 DEFERRED, 1 REJECTED_CONFLICT, 1 NOT_REPRODUCED. Có thêm 1 lỗi GCS ngoài 111 đã sửa và test CPU.

**Đừng diễn giải CPU_PASS thành GPU-pass:** Sandbox hiện không có CUDA driver. Chưa kiểm toàn bộ repository xanh, chưa có multi-seed horizon 1.000 hay source packet-trace parity tuyệt đối.

**Routing production = Neighbor82**, không dùng DSDV.

Kiểm tra lại hồ sơ sau giải nén: `python audit/master_domains_1_to_5/VERIFY_111_EVIDENCE.py`.
