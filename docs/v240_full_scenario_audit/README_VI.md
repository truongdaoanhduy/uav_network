# V240 — Kiểm toán full flow cho kịch bản đã chốt (Warp CPU)

**Trạng thái:** PASS cho các phép kiểm tra tính đúng và tích hợp đã chạy trên CPU; **chưa chứng minh mission success**, chưa kiểm tra CUDA. Giữ V235 nguyên vẹn, thử trên nhánh riêng `experiment/v240-final-scene-e2e-audit-20261204`.

## 1. YAML và kịch bản vật lý

Cấu hình: `research/zhang_xue/configs/scenario_v240_final_scene_e2e_audit.yaml`.

- Bản đồ 1.000 × 1.000m, 20×20 ô grid 50m, `dt=1s`, `horizon=1.000` bước; 6 UAV cao 50m, 2 continuous action XY, Safe Distance >50m.
- GCS cố định `(0,0,0)`; UAV spawn random X/Y trong góc phần tư hình tròn **R=150m**, chừa biên bản đồ ≥10m.
- 30 target trên **tâm của 30 ô hợp lệ** (không phải điểm continuous như preview), tất cả có **khoảng cách GCS ≥201m**, không đặt vào footprint công trình.
- 15 công trình hình hộp chữ nhật (đúng footprint trục XY) rộng **70–120m**, dài **80–140m**, cao 75m. Các footprint cách nhau tối thiểu 20m theo từng vùng AABB nếu gần nhau; toàn bộ công trình cách GCS ít nhất 160m.
- 7 radio blackout **hình tròn không giao nhau** bán kính **100–140m**, tâm đặt ngẫu nhiên tại giữa các ô trên lưới 50m (đây là điểm khác preview continuous). Các vùng không phủ phần tư vùng khởi tạo UAV R150m, có 5m đệm; khu vực này vẫn cho UAV bay xuyên vào sau khi xuất phát, nhưng link radio tại một nút bên trong blackout có gain=0. Blackout và footprint công trình **được phép chồng lên nhau** vì một là vô tuyến, một là vật cản.
- Sensor `Pd=0.9`, `Pf=0.1`, DS-only, `obs_schema_v2=true`. PHY `multi_obstacle` suy hao 12 dB trên mỗi công trình chắn 3D; GCS/MAC HELLO relay và công thức reward không đổi về bản chất.

**Không trộn kết quả V240 với V157/V235**: thay đổi số target và mật độ vùng cản làm MDP khác.

## 2. Những xung đột thực sự đã phát hiện và sửa

1. **Cấu hình fail-closed**: runner khóa `25 targets / 10 buildings / 5 blackout / Rspawn200m / GCS target exclusion 0`. Thêm chế độ riêng `scene_v240` và truyền đầy đủ cờ xuống Warp; V157–V235 vẫn giữ chế độ lịch sử.
2. **Không đặt hết đối tượng khi random**: trước sửa 256 world thì 16 world lỗi đặt 6 UAV, 28 world lỗi đặt 7 blackout (44/256). Thêm *full-team restart* cho spawn và *full-layout restart* cho blackout, fail-closed nếu thử hết giới hạn. Không được hạ ngầm số vật thể.
3. **Vùng target gần GCS bị lọt trên Warp**: `target_legal_mask` ban đầu chỉ loại công trình. Đã loại thêm vùng R201m trước bốc target; dùng đúng mask ở lúc chọn mục tiêu.
4. **Mật độ kích thước obstacle không đúng preview**: V235 nửa trục là 30–60/25–55m. Đã đổi V240 thành nửa kích thước 35–60/40–70m, xấp xỉ đúng **full 70–120×80–140m**, giữ 75m chiều cao, chừa corridor và chừa khu khởi tạo UAV.
5. **7 blackout có thể chồng lấn**: V235 chỉ tránh *trùng tâm*. V240 kiểm tra khoảng cách tâm ≥ tổng bán kính và loại các vùng phủ khu khởi tạo GCS/UAV.
6. **RNG trùng bố trí qua seed/world**: V232 hash dùng `seed XOR world_episode`, kiểm toán thấy seed44/world0 trùng chính xác seed45/world1. V240 dùng bộ đếm stateless 64-bit tách `seed`, `world+episode`, `UAV`, `restart`, `candidate`, `axis` để tránh hoán vị seed/world này; kiểm mẫu 20.480 layout không trùng nguyên bộ vị trí UAV.
7. **Runner crash khi kết thúc episode**: `coverage_percentages()` ép mask boolean sang `intp`, rồi kiểm `dtype=bool`, không thể đi vào nhánh mask theo world. Sửa kiểu dữ liệu giữ nguyên mask bool + test regression; logger/episode cuối chạy được.

## 3. Bằng chứng reset Warp CPU thực tế

`warp_cpu_multiseed_resets.json` — 20,480 scene resets, seed [44, 45, 46, 47, 48], 1024 world/seed × 4 init+resets.

- **0** lỗi geometry, failed, sai số target, bán kính UAV, phân cách UAV, sai kích thước tòa nhà, công trình lấn vùng launch, trùng/đè blackout, blacklist đè vùng launch, target bất hợp lệ.
- **0** layout 6 UAV lặp chính xác giữa các seed/world/episode trong phạm vi mẫu.
- UAV cách GCS xa nhất **149.99968m**, khoảng cách UAV gần nhau nhất **50.00003m**.
- Khoảng cách target gần GCS nhất thực sự quan sát: **215.06m**; ngưỡng tối thiểu yêu cầu ≥201m.
- `tests/test_v240_final_scene_full_flow.py`: reset 128 world, target legality + kiểm tra PHY NumPy↔Warp CPU, CPU reference reset 50 lần, selective reset, reward/obs/PHY finite, kiểm thử metrics bool mask.

## 4. Episode 1.000 bước Warp CPU (hành động SCRIPTED, không phải RL học)

| Hành động | Số bước trước done | Confirmed tại GCS | Lý do dừng | Safety fail/overflow |
|---|---:|---:|---|---|
| UAV đứng yên | 981 | 0/30 | Hết pin toàn đội | 0 / 0 |
| Bay tỏa ra | 1000 | 18/30 | Horizon truncate | 0 / 0 |
| Bay đảo hướng theo chu kỳ | 1000 | 21/30 | Horizon truncate | 0 / 0 |

Đứng yên mất pin trước 1.000 bước là hành vi năng lượng mô hình; cho thấy 180kJ không đảm bảo 1.000 giây bay treo tại chỗ. Không tự tăng pin hay sửa reward để ép đạt full target.

## 5. MATD3 và MASAC pipeline thật

- **Learner updates**: cả MATD3 và MASAC **33 updates, 320 transitions, 8 world × 40 vector-steps**, đã cập nhật trọng số/critic/optimizer; `integration_pass`, `safety_gate_pass` = true, *không phải huấn luyện đủ hội tụ*.
- **Episode dài với actor được khởi tạo nhưng không cập nhật trọng số**: để đảm bảo đủ 1.000 bước, mỗi thuật toán dùng **8 env × 1.000 steps** với `learning_starts=8192` > 8.000 transitions và `--allow-no-updates`. Đo actual full episode + logs DS/coverage/AoI/return + safety, không gắn nhãn benchmark sau học.

| Kết quả inference 8 episode chưa học | MATD3 | MASAC |
|---|---:|---:|
| Hoàn tất episode ghi log | 8/8 | 8/8 |
| Horizon truncate | 8 | 8 |
| Safety failed | 0 | 0 |
| GCS Delivery trung bình | 29.58% | 50.83% |
| Team Coverage trung bình | 28.19% | 41.44% |
| Full 30/30 success | 0/8 | 0/8 |

Không kết luận thuật toán nào tốt hơn: policy chưa được train, chỉ 1 seed, và đây không phải đánh giá hội tụ. Full30 hiện chưa đạt, môi trường khá khó do 31.1% và 34.0% vùng blackout tại 2 reset seed44.

## 6. Rủi ro & việc chưa chứng minh

- **CUDA/GPU NOT_TESTED**: Sandbox chỉ có Warp CPU (CUDA driver không sẵn); kết quả chưa chứng minh performance/parity trên RTX GPU.
- **Success rate & hội tụ NOT_PROVEN**: cần học đủ 20k episodes/5–10 seed, held-out eval và so MASAC/MATD3 sau cùng số train steps, log entropy/saturation/safety.
- **Battery-limited horizon**: test stationary hết pin tại 981 bước. Đây là lựa chọn thiết kế khoa học, cần giải thích trong paper.
- **Data/method difference from preview**: target thực tế chỉ nằm ở tâm ô 50m; blackout tâm cũng ở tâm ô 50m; hình ảnh preview V239 tạo từ tọa độ continuous nên không thể yêu cầu pixel-identical.
- **Mô hình blackout lý tưởng**: khi một UAV trong vùng, PHY gain=0; không hiệu chuẩn shadow fading theo tài liệu đo vô tuyến. Chỉ dùng như môi trường thiết kế/ablation.
- **Saturation/replay ratio**: bài smoke 33 update chưa đo được stability hay tanh saturation dài hạn.

## 7. Tái lập và ảnh thật

Ảnh từ Warp CPU thật (hai lần reset seed44): [real_warp_reset_v240_seed44.png](real_warp_reset_v240_seed44.png); tọa độ gốc [JSON](real_warp_reset_v240_seed44.json).

```bash
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python scripts/gpu/visualize_v240_real_reset.py --seed 44
python -m pytest -q tests/test_v240_final_scene_full_flow.py
python scripts/gpu/audit_v240_multiseed_resets.py --envs 1024 --resets 3
python scripts/gpu/audit_v240_full_episode_cpu.py --mode sweep --cap 1000 --output /tmp/v240_sweep.json
```

Các file `*_real_train40_s44_LOCKED.json`, `*_inference_episode1000_s44_LOCKED.json` và `full_episode_*_FINAL.json` là bằng chứng thật; gọi là `LOCKED` để phân biệt với các lần chạy debug trung gian, **không có nghĩa là kịch bản khoa học đã được frozen**.

**SELF-REVIEW**: cùng một AI sửa và tự kiểm tra mã; không có reviewer độc lập. Sửa lỗi ở mã simulation, RNG, metrics, không sửa nội tại thuật toán MATD3/MASAC. V235 và mọi YAML cũ giữ nguyên. Các metric chỉ ứng với test thực sự chạy.
