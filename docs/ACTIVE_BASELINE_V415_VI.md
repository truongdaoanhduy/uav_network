# Baseline đang được hỗ trợ — V415

Các lựa chọn được người dùng xác nhận ngày 14/12/2026: PHY giữ vị trí trong mỗi bước 1 giây; actor 91 chiều; hoàn thiện MATD3/MASAC hiện tại và bảo tồn nhưng ngừng hỗ trợ các chế độ cũ.

| Thành phần | Hợp đồng hiện tại |
|---|---|
| Runner | `baselines_clean/unified_e2e_train_eval_2xt4.py` |
| Thuật toán | Canonical MATD3 hoặc MASAC FP32; một seed 44 |
| World | 6 UAV + GCS; map 20×20 ô, mỗi ô 50 m; dt=1 s |
| Scene | 15 target, 10 building, 3 blackout; UAV cao 100 m |
| Observation | `v395_91d`; actor dùng cảm biến cục bộ và HELLO đã nhận |
| Action liên tục | 5: XY và ba công suất HELLO/DATA/ACK |
| Action rời rạc | 8: SILENT, UAV0..5, GCS |
| Công suất UAV | Mỗi head học riêng trong [0,025; 0,1] W |
| ACK | Head thuộc UAV nhận DATA; không bắt buộc cùng công suất DATA; GCS cố định 0,1 W |
| DS/AoI | Zhang MAX, raw uint16 counts, mf=me=0,8; eta=0; blackout AoI reward=0 |
| Reward/safety | C3 GCS strict; phạt mềm no-shield; energy preflight bật |
| PHY | Vị trí cố định trong tick; MAC vẫn chạy theo sự kiện microsecond |

YAML khoa học: `research/zhang_xue/configs/production_v395_neighbor82_effective_contract.yaml`. Factory ghi các override thực thi vào runtime/checkpoint contract. Tên V395 của YAML không làm mất các sửa V414/V415.

## Chạy một lần kiểm chứng nhỏ

Cài đúng `requirements.txt` trên Vast hoặc `requirements/cpu.txt` trên CPU. Từ root repo:

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 --mode single_gpu --device cuda:0 --seed 44 --num-envs 8 --obs-dim 91 --cont-dim 5 --disc-dim 8 --horizon 64 --outer-steps 256 --warmup-outer-steps 16 --batch-size 128 --replay-steps-per-env 256 --utd 1 --eval-envs 0 --eval-interval 0 --log-interval 32 --checkpoint-dir /tmp/uav_v415_matd3 --save-full-checkpoint
```

Đổi `--algo masac` và thư mục checkpoint cho MASAC; đổi `--device cpu` để dùng CPU. Lượt ngắn kiểm tra flow, không chứng minh hội tụ hoặc chất lượng policy. Một seed có thể có nhiều world song song; điều đó không đồng nghĩa thí nghiệm nhiều seed độc lập.

## Kiểm chứng và cách đọc failure

```bash
python scripts/maintenance/run_baseline_regression_v415.py --junitxml=/tmp/uav_v415_regression.xml
python -m pytest -q
```

Lệnh đầu dùng danh sách công khai trong `tests/active_baseline_v415.json`: toàn bộ test V395 trở đi tại mốc V415 và các guard RF/energy/replay trước đó được ghi tên cụ thể. Bộ này còn kiểm tra một số opt-in ngoài profile mặc định; PASS không biến chúng thành chế độ được hỗ trợ.

Lệnh thứ hai vẫn chạy toàn repository, gồm các kiểm tra lịch sử mâu thuẫn hợp đồng hiện tại. Không xóa test, đổi failure thành skip hoặc gọi kết quả này PASS khi còn failure. Báo cáo V415 ghi riêng hai kết quả.

Runner hồi quy chạy đủ danh sách qua các tiến trình con. Các bài ép cấp phát gần đầy VRAM và scale 1.024 world có tiến trình riêng; mọi exit code/failure được giữ và JUnit tổng hợp chứa đủ các nhóm. Không dùng failure của test trước làm giảm bộ nhớ khả dụng cho bài ép VRAM sau.

V415 chặn overflow hoặc observation/action/reward không hữu hạn trước normalization, replay và optimizer. Kiểm tra này đồng bộ một scalar GPU mỗi tick; adapter không tự thêm đồng bộ telemetry vào hotpath CUDA. Trước đây, kiểm tra muộn ở kỳ log có thể để dữ liệu lỗi cập nhật learner trước khi báo lỗi.

## Các chế độ được giữ để đối chiếu

92D, sampled dynamic PHY, đa kênh, shield, acceleration-energy opt-in, eta>0/EWMA, asymmetric DS, scene tùy ý, CPU reference cũ và API V78/V5.7 không thuộc profile được hỗ trợ. Không gọi các lỗi của chúng đã sửa chỉ vì baseline vượt bộ kiểm thử. Các checkpoint khác ABI hoặc khác source/science contract phải bị từ chối; 91D không có nghĩa tự động nạp được checkpoint từ một revision khác.

Không đổi mô hình động cơ hay ACK sidecar trong lượt này. ACK trực tiếp ngoài hàng CSMA giữ hành vi nguồn UavNetSim; không tuyên bố đây là mô hình một frontend half-duplex vật lý hoàn chỉnh. Cập nhật PHY theo lát thời gian cũng không phải mô phỏng chuyển động liên tục chính xác.

Các giới hạn được báo riêng: kiểm chứng phần cứng RTX3060 không chứng minh T4; memcheck không chứng minh không có mọi race; một bộ test PASS không chứng minh tuyệt đối không còn lỗi. Các timestamp trigger chẩn đoán và sai lệch trace nhiều chặng cũ còn được giữ trong danh sách tồn đọng, không đổi nghĩa thành đã đóng.

Tài liệu V267 cũ được giữ tại `docs/archive/README_V267_HISTORICAL_20261214.md`. Không lấy các mặc định 40/20/7, altitude50, hidden-BN hoặc action2 của tài liệu đó để chạy baseline hiện tại.

## Đóng lỗi CCA event-budget của V415

Bản vá trong nhánh `fix/v415-masac-cca-event-budget-20261214` khắc phục các lượt thăm dò CCA không cần thiết khi kênh bận, **không tăng max_events=4096**, giữ lưới slot cũ và ABI 16 ref. Đã kiểm chứng CPU (620 PASS/0 FAIL/100 SKIP), Vast RTX 3060 (718 PASS/0 FAIL/2 SKIP), MATD3/MASAC seed 44 mỗi thuật toán 256 bước. Đây là kiểm tra luồng chạy, không phải kết quả hội tụ hoặc chứng minh an toàn. Chi tiết nguyên nhân, file sửa, bằng chứng và giới hạn ở [V415 CCA closure](V415_CCA_BASELINE_CLOSURE_20261214_VI.md).
