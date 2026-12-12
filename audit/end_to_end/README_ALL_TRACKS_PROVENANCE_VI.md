# Bằng chứng V394 từ đầu đến cuối

File bắt đầu: `V394_ALL_TRACKS_FROM_START_TO_FINISH_START_HERE.md`.

**Giữ nguyên toàn bộ nguồn 2+1** từ ZIP gốc ở `original_user_input/`:
- `adjudication/track1_adjudicated.md`, `track2_adjudicated.md`, `track3_adjudicated.md`
- `discovery/track1_A.md`, `track1_B.md`, `track2_A.md`, `track2_B.md`, `track3_A.md`, `track3_B.md`
- `patches/V394_REMAINING_21_SURGICAL_PATCH_GUIDE_VI.md`, `patches/kaggle_2xt4_parity_gate.py`

**Bảng đã chuẩn hóa**: `ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.{json,csv}`, `UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json`, `TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json`, `TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json`.

**Báo cáo đọc người**: `BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md`: 111 mục Miền 1–5, 21 mục Track1 tái thẩm định, 14 hạng mục sửa Track3, 10 hạn chế Track3 và 31 mục Track2.

**Khóa chính xác tính chất CPU/GPU**: `ENVIRONMENT_GPU_GATE_EVIDENCE.json`; không có NVIDIA CUDA driver; CPU-selected test PASS không thể thay thế GPU parity.

**Source diff**: các patches ở `audit/domain*/`, `audit/track1/`, `audit/track2/`, `audit/track3/`, plus Git commit text `GIT_HISTORY_TRACK1_TO_TRACK2.txt`. Toàn bộ mã nguồn hiện hành được giữ trong ZIP, không chỉ các patch.

**Vérifier**: `python audit/end_to_end/VERIFY_CONSOLIDATED_ZIP.py /path/to/full_source.zip` để kiểm tra hash từng file, 2+1 originals, số records, CPU logs và UavNetSim source.
