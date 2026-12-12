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
