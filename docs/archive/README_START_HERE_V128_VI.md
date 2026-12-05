# UAV V128 — scenario-first independent audit (28/11/2026)

Gói này chứa **toàn bộ mã nguồn V127 651-entry theo bản user cung cấp + test/script và kiểm toán V128**. Giữ nguyên 30 source Python trong `uav_network/algorithms` và hai YAML active; chỉ thêm tài liệu/test và cập nhật root source manifest. Xem `docs/V128_SCENARIO_FIRST_INDEPENDENT_REAUDIT_VI.md` và `outputs/v128_scenario_first/` trước.

**TUYỆT ĐỐI KHÔNG xem đây là bản scenario đã freeze hoặc MATD3/MASAC đã hội tụ.** `v124_freeze_readiness_gate.py` cần trả exit=2 `BLOCKED_NOT_FROZEN` cho đến khi G01–G08 được nghiệm thu độc lập. Mục tiêu phiên này là xác minh các code fixes V127, phát hiện logic DS/action sai, kiểm thử giới hạn trên Vast và lưu đầy đủ bằng chứng thực có.

## Các bản sửa/thay đổi
- V127 đã có C19/C100/C101/C102 fixes. V128 **không tự thay physics/radio/DS** khi chưa có dynamic gate. Đối chiếu 5 file patched trên RTX3060 với SHA256 V127 trong báo cáo.
- Mới thêm `tests/test_v128_scenario_evidence_contracts.py` (7 passed, 48 subtests) và `scripts/maintenance/v128_scenario_evidence_gate.py` (fail-closed scientific status), báo cáo/CSV toàn bộ 102 conflicts và bảng paper provenance.
- Sửa kết luận Zoom: `mf_wide=.60` không bắt buộc dùng Narrow vì 3 positive => mT=.936. Không thêm actuator vô nghĩa.

## Tái lập (trong source root, venv có requirements)
```bash
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
python -m pytest -q tests/test_v128_scenario_evidence_contracts.py tests/test_v127_bugfixes_and_consolidation.py
python scripts/maintenance/v128_scenario_evidence_gate.py --output outputs/v128_scenario_first/recheck.json
python scripts/maintenance/v124_freeze_readiness_gate.py --output outputs/v128_scenario_first/v124_recheck.json  # exit 2 intended
```

Trên CUDA GPU (chỉ nếu `torch.cuda.is_available()` và `wp.is_cuda_available()`) hãy chạy test subset và 4096×900 gate trong tài liệu. Không thay YAML để làm đẹp kết quả hoặc ép checkpoint. Không bật training `run_v115_canonical_ds_baseline.py` cho đến khi freeze accepted.

## Bằng chứng trước đó và log không nằm trong ZIP
Nguyên bản V127 đã chứa rất nhiều historical logs V119–V127, xem `outputs/`. **V125 raw log archive toàn phần không được đính kèm trong V127 ZIP**; xác nhận tồn tại trên Sandbox Ubuntu `/home/aduy/Downloads/UAV_V125_REAL_VAST_FULL_AUDIT_LOGS_20261128.tar.gz`, SHA256 `6da7eb4d2545bb42ac80b5478a033b33ddf6ea53d0e5046e9f97e91a0c94052d`. Không ghép các log từ V125 thành V127 fresh runs.

**Máy Vast được sử dụng cho kiểm tra:** RTX3060/12GiB, driver 595.91.07, env Python 3.10 `.../UAV_V125_INDEPENDENT_AUDIT_20261128/py310`. Source baseline commit `6cdbf6d54acf01b5a6a94454bcf2ba430cc4284a`; bản sao V127 patched ở `/workspace/UAV_V128_PHASE1_REAUDIT_20261128/src`, KHÔNG push GitHub.


## Bằng chứng mới chạy thật trên Vast GPU (khác log lịch sử)
- Source copy từ commit canonical, tái áp dụng 5 code fixes V127, 5 SHA256 trùng ZIP.
- CUDA RTX3060 **4096 env ×900 step, 0 reset**, status PASS exit 0; 0 world safety/overflow/nonfinite/energy increase/physical violation, peak 2576 MiB. JSON receipt `outputs/v128_scenario_first/V128_FRESH_VAST_GPU_RECEIPT.json`; milestone log tại cùng thư mục. Full remote raw JSON/console log chỉ nằm trên máy Vast ở các paths trong receipt (chưa chuyển toàn bộ vào ZIP).
- Bộ test Vast độc lập: 31 pass +9 subtests, 18 pass +7 subtests. Đã chạy bổ sung dynamic assertion reward negative/NaN/Inf CPU/GPU.
- Chưa chạy whole-world CPU/GPU event-level parity; chưa đạt scientific freeze, chưa train MATD3/MASAC.

**G01 mới:** bài calibration nhiều tổ hợp chạy CPU trên Vast được dừng trước khi trả kết quả để tránh phát sinh chi phí; không có fresh 45-run result. Các file calibration V120/V121 trong V127 là lịch sử, không thay thế gate G01 hiện hành. Script tái chạy CUDA `scripts/maintenance/v128_run_fresh_vast_gates.sh` đã kiểm tra cú pháp; không tự động training.
