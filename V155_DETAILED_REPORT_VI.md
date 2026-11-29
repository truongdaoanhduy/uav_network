# V155 — Kiểm toán cuối vòng về kịch bản UAV DS-only XY2 (29/11/2026)

**Phạm vi:** Cấu hình V103 H900, 6 UAV, mục tiêu tĩnh, DS belief map, network CSMA/CA surrogate, GCS cố định. Learned Packet Next-hop V153 giữ ở mô-đun CPU optional/OFF; không đào tạo routing hoặc thêm action ở giai đoạn này.

**Kết luận chính:** Sửa được toàn bộ 6 lỗi release/pytest còn lại của V154, nhưng **KHÔNG công bố đã chứng minh complete packet-event CPU–Warp parity hoặc tương đương UavNetSim gốc**. Không đổi source hành vi mô phỏng và không can thiệp tiến trình MASAC V151 H1000 trên Vast.

## Kết quả chạy thật và bằng chứng

- Full repository: **864 PASS; 0 FAIL; 34 SKIPPED; 202 subtests PASS**, 80,04 giây (xem evidence/full_repository_pytest.log). Đã chạy toàn repository chứ không chỉ thư mục tests/.
- Bộ tests + audit bổ sung: 737 PASS; 33 SKIPPED; 121 subtests PASS (xem evidence/full_pytest_v155.log). Khác phạm vi thu thập, không được so trực tiếp số đếm.
- V154 trước sửa: 844 PASS; **6 FAIL**; 33 SKIPPED; 202 subtests PASS. Hai test thiếu V127, một thiếu V136 và ba test 500-dòng/portable policy; trong V155 các nguyên nhân đã được xử lý có bằng chứng.
- Full source policy V155: **649 files, 0 violation**; nguồn SHA manifest 647 và research SHA manifest 142 PASS.
- CLI `--help` sáu launcher: **6/6 giống hệt** trước và sau refactor. Bản sao lịch sử V151 script được giữ nguyên byte ngoài active repo, không dùng để chạy training.
- Kịch bản V103 SHA256: `3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5`.
- Thuật toán canonical SHA256: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`. **33/33 tệp V136 frozen lineage khớp**.
- Preflight V155: MASAC H900 PASS; MATD3 H900 PASS; MASAC H1000 BLOCKED (exit2). Chỉ cổng standalone mới bảo vệ tương lai; V151 cũ vẫn H1000.
- CPU 4 seed H900 và GPU 4096x900, các cổng MAC clean-room DES được thực thi từ V154; **log được sao chép nguyên bản**, không tuyên bố V155 chạy lại các bài GPU này.

## Ba nhóm nguyên nhân đã giải quyết trong V155

**V127 / V136 bằng chứng bị thất lạc khỏi working tree, không phải mất vĩnh viễn:** Các JSON gốc còn trong `UAV_V136_PHASE1_DS_SCENARIO_LOCK_FROZEN_FULL_SOURCE_PAPERS_LOGS_CONFLICTS_20261128.zip` ở kho lưu trữ Ubuntu. Khôi phục 3 tệp và ghi SHA của từng archive member tại `reports/RESTORED_HISTORICAL_EVIDENCE_PROVENANCE.json`. Dữ liệu V127 pilot 3 seed × 300 bước là lịch sử, không được dùng như kết quả 900 bước.

**7 file Python vượt 500 dòng và 2 ZIP nhị phân trong cây nguồn:** Sáu launcher có argparse/validation chèn trong hàm `main`; tách ra module `scripts/gpu/v155_cli/`, chuyển ZIP và generated patch cũ sang `evidence/source_history/`. Đối chiếu `--help` + runtime-tail hash + full regression. Một bản generated script cũ >500 dòng được lưu nguyên dạng bên ngoài source, không giả vờ rằng tệp đã được refactor.

**Một audit test V149 sai đường dẫn khi chạy từ repo:** `audits/v149/evidence/test_real_v149_alpha.py` dùng `parents[2]/source` cho đường dẫn khiến pytest toàn repository lỗi ngay ở collection; sửa thành `parents[3]`. Test đó thực thi các assert ở module-level khi import; full pytest đã PASS.

## Xung đột, sai khác và giới hạn vẫn còn

| ID | Trạng thái xác minh | Phải làm gì khi viết paper hoặc chạy tiếp |
|---|---|---|
| V154-01 | **OPEN:** YAML V103 H900 nhưng training Vast V151 H1000 | Không gộp vào cùng experiment ID. Cổng H900 đã tồn tại; cần sử dụng cho các lần chạy paper-comparable mới, hoặc mô tả H1000 như kịch bản khác. |
| V154-02 | **CONFIRMED CPU counterfactual:** stationary H1000 seed45 hết pin bước 981 | Đây KHÔNG phải dự đoán MASAC cũng hết pin ở bước 981; phải xem terminal reason từng run. |
| V154-06 | **KNOWN DESIGN DIFFERENCE:** upstream UavNetSim FIFO queue.Queue + waiting_list + cap200; V103 chọn DATA có tuyến, ưu tiên E2E_ACK, cap64 | Ghi là UavNetSim-inspired surrogate, không ghi là SimPy UavNetSim nguyên bản hay identical FIFO. |
| V154-13 | **OPEN:** G05 25 bước sensor/DS scoped parity PASS, nhưng HELLO/MAC có sai khác và RNG không đồng bộ | Chưa có exact full packet-event CPU–Warp parity; cần paired RNG/event trace hoặc tuyên bố rõ distributional surrogate. |
| V154-14 | **SCIENTIFIC ASSUMPTION:** building loss 12 dB, calibration sensing/DS | Đánh dấu là giả định tham số chưa xác thực với thực địa, không gọi là lỗi code. |
| V154-15 | **DEFERRED:** V153 learned per-packet next-hop chỉ tích hợp CPU, mặc định OFF | Chỉ đưa vào Phase 3 sau baseline; không thêm action vào XY2 ở đây. |
| V154-16 | **DEFERRED:** replay raw/shielded action, MASAC per-agent alpha và convergence | Thuộc phương pháp RL, không phải bug vật lý đã xác nhận. |
| V154-17 | **OPEN SCOPE:** 34 GPU/device skipped trong full suite | Không được coi CUDA full coverage chỉ vì test CPU xanh; các GPU gate V154 chỉ bao phủ phạm vi nêu trong log. |

**Các mục V154-03/04/05/07/08/09/10/11/12 đã được sửa hoặc xác minh chính xác theo ma trận JSON; không tái diễn kết luận 48 warnings V150 là 48 lỗi hiện hành.**

## Quyết định về khóa kịch bản

- **Có thể dùng V103 H900 làm engineering-locked scenario candidate**, kèm nguồn mô hình và định nghĩa MAC/queue surrogate; test đã cho bằng chứng runtime H900 ở các mẫu kiểm tra.
- **Chưa thể công bố "exact CPU–Warp protocol reproduction / original UavNetSim parity proven".** Đây là giới hạn phương pháp còn mở và không được sửa bằng cách đổi nhãn test PASS.
- Baseline V151 MASAC H1000 đã chạy trước đó ở source độc lập; **không đổi, không restart và không merge**.

## Cấu trúc ZIP và hướng dẫn

`source/` là full tracked source GitHub commit `ed850b7f818d8d2ab1ee7e3e23df48f22d5320cb`; `source/outputs/v127_audit_and_action_pilot/` là bằng chứng V127 original zip (không track trong Git); `reports/` gồm conflict JSON, provenance, bản kiểm toán và tool packaging; `evidence/` gồm raw pytest, CPU/GPU log V154, lịch sử dữ liệu gốc, CLI diff, status Vast và source historical archives.

Xem `reports/V155_REPRODUCE.md` để chạy các cổng kiểm tra từ ZIP độc lập, phân biệt CPU và GPU.
