# V394 Domain1–5 — ALL 111/111 confirmed audit issues, all available fixes and complete source

**Bắt đầu từ file này** khi giải nén ZIP:

1. `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md` — toàn bộ **111 ID**, mỗi lỗi có nguyên nhân, sửa/không sửa, bằng chứng, giới hạn, đường dẫn source.
2. `audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md` — **21 mục chưa CPU_PASS**, giải thích vì sao chưa làm triệt để; 15 partial, 4 defer, 1 rejected, 1 not reproduced.
3. `audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.csv` và `.json` — máy đọc, đối chiếu 111/111 từ chỉ mục gốc.
4. `audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json` — đường dẫn log có thật và SHA256; không có 1 tệp log tham chiếu bị thiếu.
5. `audit/master_domains_1_to_5/KNOWN_TEST_FAILURES_AND_LIMITS.md` — mọi lời kết luận pass phải kèm phạm vi/ngoại lệ.
6. `audit/domain1..domain5/` — 5 hồ sơ báo cáo gốc, 5 kế hoạch sửa đầy đủ, patch diff, test RED/GREEN, nguồn kiểm toán lịch sử.
7. `research/zhang_xue`, `uav_network`, `scripts`, `configs`, `tests`, `third_party/UavNetSim` — **full source tích hợp D1..D5** với upstream UavNetSim ghim `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
8. `SOURCE_SHA256_MANIFEST.txt` — SHA256 mọi entry trong ZIP; `RELEASE_METADATA.json` là manifest phát hành.

**Không có** model checkpoint, torch `.pt/.pth`, render, logs runtime nặng, hay lịch sử `.git` (gồm các Git patches/commit IDs để tái dựng). Dữ liệu này không cần để xem toàn bộ **source + audit** nhưng checkpoint training cũ không có trong gói.

**Production routing = Neighbor82. DSDV legacy không bật trong production.**

**CPU only**: bộ regression tích hợp cuối là 412 passed + 143 subtests; chưa có CUDA driver và GPU parity.
