# V397 — trạng thái các lượt thử full CUDA World

Bảng này được sinh từ receipt đã hoàn tất. Build hoàn tất, smoke chạy được và scientific parity là ba mức bằng chứng khác nhau.

| Lượt | Thời gian s | Exit code của child | Bước CUDA đã quan sát | Pass marker |
|---|---:|---:|---:|---|
| [No-inline, PTX mặc định](../../audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_WARM_NOINLINE_ALL_600S.json) | 600.719 | 124 | 0 | không |
| [Forward-only toàn cục](../../audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_FORWARD_ONLY_NOINLINE_ALL_600S.json) | 324.575 | -15 | 0 | không |
| [Forward-only + unroll 0](../../audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_FORWARD_UNROLL0_NOINLINE_ALL_600S.json) | 600.717 | 124 | 0 | không |
| [CUBIN + unroll 0, O3](../../audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_CUBIN_UNROLL0_NOINLINE_ALL_600S.json) | 600.721 | 124 | 0 | không |
| [CUBIN + unroll 0, O0](../../audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_CUBIN_OPT0_UNROLL0_NOINLINE_ALL_600S.json) | 601.858 | 124 | 0 | không |

**Số lượt đạt smoke 8 bước: 0.**

Các lượt noinline-all nằm trong cây thử nghiệm V396 cô lập. Source gốc, patch 39 file/156 function và manifest của cây thử có trong `audit/v396_matd3_followup/evidence/gpu/TRY_NOINLINE_ALL.patch` và manifest cùng tên. Receipt ghi hash các Python file thật được dùng. Không promote các tùy chọn compiler hay noinline vào World production.

Lượt WARM cho phép cache, nhưng đường cache thực tế là `/workspace/v396-warp-cu12-cache/1.18.0/1.18.0`; có cache miss. Không dùng tên file để gọi nó là benchmark warm cache.

Lượt forward-only bị dừng chủ động sau khi đọc source xác nhận MAC đã tắt backward sẵn và dùng cùng PTX. Child exit -15 do SIGTERM, tương ứng launcher exit 241 ở shell; xem STOP_REASON.json. Không ghi lượt này thành timeout tự nhiên.

Tắt unroll giảm source CUDA 1.071.283 → 977.361 byte, nhưng PTX chỉ giảm 57.647.501 → 57.626.801 byte. Lượt này vẫn timeout 600 giây tại load/JIT. Đó là bằng chứng rằng thay đổi unroll đã thử chưa giải quyết nút thắt.

CUBIN được thử để chuyển phần biên dịch GPU ra khỏi driver PTX JIT khi nạp. Nếu timeout ở build_cuda, việc đổi định dạng chỉ chuyển công việc sang bước build, chưa giải quyết độ phức tạp compiler. Các tùy chọn optimization-level, nếu có, được ghi riêng trong command/receipt.

**Scientific parity, hiệu năng production và hội tụ: chưa chứng minh.** Ngay cả một smoke pass chỉ chứng minh số bước cụ thể trong receipt. Kết quả online learner của báo cáo chính vẫn là CPU World + CUDA learner.

Tái chạy launcher với --trial-root trỏ tới một bản sao cô lập đã áp đúng patch, --cache-dir là thư mục cache được tạo trước, và --out-prefix mới. Giữ log và receipt; không ghi đè evidence cũ.

## Phiên bản startup probe đã khôi phục sau review V398

Cả năm receipt trên dùng probe có SHA256 `f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d`. File đúng byte đã được lấy lại từ `/workspace/v396-noinline-all-trial/probe_world_startup_v396.py` trên Clore và giữ tại [probe_world_startup_v396_f18d0de6.py](../../audit/v397_followup/before/probe_world_startup_v396_f18d0de6.py).

Bản lịch sử khác ở `audit/v396_matd3_followup/clore_runtime_sources/probe_world_startup_v396.py` vẫn giữ nguyên SHA `b191acccd898acb1308887c124a5e19f2746b3a934b206b922c5f859062aaf24`. Bản đó phát `REAL_WORLD_STEP`/`REAL_NEIGHBOR82_WORLD_PASS`; nó không phải probe đã dùng trong năm lượt V397. Probe f18 phát `REAL_CUDA_STEP`/`REAL_NEIGHBOR82_CUDA_WORLD_PASS`, đúng định dạng launcher đọc.

Khi tái dựng trial trong **một thư mục mới cô lập**, chọn probe f18 và đặt tên `probe_world_startup_v396.py` tại root của trial. Launcher hiện kiểm hash này trước khi mở log hoặc tạo child, và từ chối phiên bản khác. Ví dụ sau khi đã dựng đúng cây noinline và tạo cache riêng:

```bash
cp audit/v397_followup/before/probe_world_startup_v396_f18d0de6.py /path/to/new-isolated-trial/probe_world_startup_v396.py
python -m audit.v397_followup.run_cuda_world_warm_trial --trial-root /path/to/new-isolated-trial --cache-dir /path/to/new-cache --budget-s 600 --out-prefix /path/to/new-evidence-prefix
```

Cây noinline dùng [patch 39 file](../../audit/v396_matd3_followup/evidence/gpu/TRY_NOINLINE_ALL.patch) và [manifest](../../audit/v396_matd3_followup/evidence/gpu/TRY_NOINLINE_ALL_MANIFEST.json). Nếu dựng từ source mới hơn, bản `event_queue_v383.py` trước ACK timing cần lấy từ [snapshot đã giữ](../../audit/v396_matd3_followup/evidence/event_queue_before_ack_timing.txt) trước khi áp patch; đối chiếu manifest của trial sau khi dựng. Không chép thay đổi compiler vào cây production.

Kiểm provenance hiện xác nhận cả năm probe hashes và ba launcher hashes được ghi. Hai receipt sớm không ghi launcher hash; dữ liệu đó vẫn để thiếu, không điền hồi tố. Các launcher đã được ghi hash được giữ tại `audit/v397_followup/before/RUN_CUDA_WORLD_WARM_TRIAL_V2.py`, `V3.py` và `V4.py` tương ứng tên đầy đủ trong thư mục.

Test hồi quy launcher là **CPU unit test với child được giả lập**, không phải thêm một CUDA World smoke pass. Năm kết quả thất bại và số bước CUDA bằng 0 ở bảng trên không thay đổi. Chi tiết RED/GREEN và thiếu sót đã sửa: [REVIEW_FIX_V398_VI.md](../v398_method_trials/REVIEW_FIX_V398_VI.md).
