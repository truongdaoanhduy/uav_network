# V417 — chốt kịch bản, giữ phần thuật toán để nghiên cứu sau

Nguồn kịch bản: V416 `e909b60`, ngày 14/12/2026. V417 giữ nguyên mã mô phỏng, vật lý, loss, actor, critic và optimizer của V416. Thay đổi nằm ở quản lý test, khóa nguồn và CI. Báo cáo kết quả chạy cuối cùng nằm trong `VALIDATION_REPORT_V417_VI.md` của gói bàn giao; không dùng số PASS của V416 thay cho một lần chạy V417.

## Kịch bản cố định

MATD3/MASAC; một seed 44; 6 UAV + GCS; bản đồ 1.000×1.000 m, 400 ô; độ cao 100 m; 15 target, 10 building, 3 blackout. Bước môi trường 1 giây, horizon tối đa 1.000; vị trí được giữ cố định cho PHY trong từng bước. Actor nhận 91 chiều từ cảm biến cục bộ và HELLO đã giải mã, không đọc trạng thái thật của UAV khác. Action có XY và ba công suất HELLO/DATA/ACK học riêng trong 0,025–0,1 W, cộng 8 lựa chọn route gồm SILENT. Giữ raw uint16 DS MAX, eta=0, C3 strict, no-shield và preflight năng lượng.

ACK của UAV được học riêng; không ép bằng DATA. ACK phía GCS dùng 0,1 W. Va chạm là cờ rủi ro hình học trong mô hình no-shield, không phải bằng chứng va đập vật lý. Out-of-bounds được thống kê riêng. Tiêu thụ năng lượng không bao gồm phần pin bị xóa khi UAV ngừng hoạt động.

## Xử lý 280 testcase lỗi lịch sử

| Quyết định | Số ca lỗi V416 | Ý nghĩa |
|---|---:|---|
| Giữ và chuyển sang fixture/API hiện hành | 26 | Tiếp tục kiểm tra cảm biến, DS, pin, RF, custody, metadata, coverage và event budget thật |
| Gỡ assertion hết hiệu lực | 254 | Bản sao audit, launcher/preset cũ, actor ABI cũ, DSDV cũ, shield cũ, seal SHA và ablation năng lượng đã bỏ |

Gỡ theo định nghĩa hàm làm cả các biến thể tham số PASS/SKIP của cùng hợp đồng cũ không còn được thu thập. Sau đợt đầu, 4.744 node cũ còn 4.398 node: 346 node được bỏ, không phải 346 lỗi được sửa. Khi chạy lại, một seal V353 trước đó PASS phát hiện SHA của các test cũ đã đổi; seal phát hành này cũng được gỡ, có lý do riêng. Tám kiểm tra khóa mới được bổ sung. Một guard CI trước đây yêu cầu tên launcher V253/V254/V255 cũng được chuyển sang kiểm tra khóa và runner toàn repository hiện hành, không xóa guard CI. Không đổi các ca gỡ thành PASS và không thêm blanket skip/ignore.

Ma trận từng ca và diff gỡ test nằm trong gói bàn giao; lịch sử nguyên bản có thể xem tại commit cha. Giữ các helper còn được test khác import. Các assertion hành vi được chuyển chỉ sửa fixture/API: bố trí q_expiry 4Q, kernel FoV thêm cooldown, RF trần 0,1 W, raw uint16 được hỗ trợ, reset đúng episode, phân biệt GCS credit/local discovery, và reserve năng lượng phải bao được debit thực thay vì khóa một hằng số của ablation cũ.

## Khóa nguồn và nơi được sửa tiếp

`research/zhang_xue/SCENARIO_LOCK_V417.json` khóa SHA-256 của 610 file môi trường/cấu hình và 8 symbol dùng chung. Checker phát hiện file thay đổi/mất, nguồn mới trong các thư mục đã khóa, và đổi riêng hằng số/hợp đồng trong file chứa cả learner. Không có lệnh tự động đóng dấu lại.

```bash
python scripts/maintenance/verify_scenario_lock_v417.py --check
```

Về sau chỉ phát triển learner/actor/critic/loss/optimizer ở `baselines_clean`, `uav_network/algorithms`, hoặc `research/zhang_xue/src/zhang_xue/learners`, ngoại trừ các bridge và symbol được kê trong manifest. Giữ `Neighbor82ActionAdapter`, physical constants, `actor_adapter.py`, reward/KPI và các bridge Warp/checkpoint thuộc hợp đồng môi trường. Không viết thuật toán mới vào `scripts/gpu`: thư mục này chứa các helper mô phỏng và mã lịch sử đã khóa.

Khóa là hàng rào kiểm chứng trong Git/CI, không phải quyền bất biến của hệ điều hành. Muốn đổi một phần đã khóa trong tương lai phải tạo phiên bản kịch bản mới và kiểm chứng lại; không sửa manifest để che drift. Thay thuật toán hoặc mã thuộc source digest sẽ làm checkpoint cũ không còn đủ điều kiện exact resume; không bỏ guard này.

## Luồng end-to-end

1. Kiểm tra khóa và cấu hình hiệu lực, khởi tạo world/RNG/buffer theo seed 44.
2. Đọc quan sát 91D; warmup ngẫu nhiên hợp lệ, sau đó actor sinh XY/HELLO/DATA/ACK và route hợp lệ.
3. Kiểm tra năng lượng trước bước; thực thi động học, cảm biến và mạng một kênh; xử lý CCA/backoff/DATA/ACK/retry/TTL/custody/blackout.
4. Tính GCS reward, trạng thái kết thúc/truncated và KPI riêng; lưu transition cùng next observation đúng biên episode.
5. Lấy batch FP32 từ replay, cập nhật MATD3 hoặc MASAC; chỉ reset các world cần reset.
6. Eval giữ world đến cuối episode rồi drain TTL trong im lặng để tính matured PDR; báo coverage, năng lượng và rủi ro.
7. Lưu full-session checkpoint nguyên tử; resume kiểm tra toàn bộ learner/replay/world/RNG trước khi chép trạng thái sống.

## Chạy và kiểm chứng lại

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/verify_scenario_lock_v417.py --check
python scripts/maintenance/run_full_regression_v417.py --output outputs/v417/full_cpu
python scripts/maintenance/run_baseline_regression_v415.py --junitxml=outputs/v417/supported_cuda.xml
python scripts/maintenance/verify_source_manifests.py --check
```

Runner toàn repository tự thu thập mới và chạy mọi file còn lại, không dùng inventory cũ để tránh bỏ sót. Nó kiểm tra exit code, có XML cho mọi nhóm và tách riêng ba test cấp phát VRAM lớn. Số node thu thập và số JUnit/subtest được báo riêng. CI đã chuyển từ launcher V240–V271 sang chính luồng kiểm tra này.

Ví dụ chạy training thật, đổi `--algo masac` cho thuật toán còn lại:

```bash
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 \
  --mode single_gpu --device cuda:0 --seed 44 --num-envs 1024 \
  --replay-capacity 1000000 --batch-size 2048 --utd 2 \
  --outer-steps 24 --warmup-outer-steps 4 --horizon 1000 \
  --obs-dim 91 --cont-dim 5 --disc-dim 8 \
  --eval-envs 2 --eval-interval 24 --eval-horizon 64 --log-interval 4
```

Đây là lệnh kiểm tra đường chạy, chưa phải ngân sách để kết luận hội tụ. Có thể tăng số bước/lịch cập nhật trong phần nghiên cứu thuật toán; giữ profile môi trường đã chốt. Để lưu đầy đủ, thêm `--checkpoint-dir outputs/session --save-full-checkpoint`; full replay một triệu transition cần thêm RAM/đĩa khi lưu. `--resume-from` phải dùng cùng hợp đồng checkpoint, seed, source digest và kích thước replay.

Kết quả RTX3060 không chứng minh mọi GPU/toolchain khác. Kiểm tra sanitizer không thay thế chứng minh hết mọi race; kết quả test không thể bảo đảm mã không có lỗi tiềm ẩn. V417 nhằm chốt baseline trong miền đã kiểm chứng, không tự sửa hay bật các mode khoa học khác. Hội tụ policy được để lại đúng yêu cầu.
