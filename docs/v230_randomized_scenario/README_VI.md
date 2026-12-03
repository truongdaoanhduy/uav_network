# V230 — Kịch bản UAV random hình học (tách khỏi V157)

## Nguồn và phạm vi

Tạo từ V229 `17091b72`; branch `experiment/v230-random-25targets-10buildings-5blackouts-20261203`.
YAML mới: `research/zhang_xue/configs/scenario_v230_random_25targets_10buildings_5blackouts.yaml`.
V157 và canonical MATD3/MASAC không đổi nội dung; V230 là **một MDP khác**, không ghép số đo trực tiếp.

## Cấu hình

- 1,000 × 1,000 m, grid DS 20×20, 6 UAV, altitude 50 m, horizon 1,000 × 1 s, 2 action XY.
- 25 static target cells ngẫu nhiên trong 400 cell (loại tâm ô nằm trong building); mỗi episode, seed/world/episode quyết định target và hình học.
- Sensor Bernoulli `Pd=0.90`, `Pf=0.10` (tham số giả định, chưa hiệu chuẩn); camera cố định hướng xuống, FoV radius=50 m.
- 10 buildings hình trụ; bán kính 45 m, cao ngẫu nhiên 70–80 m, tâm tại các ô 50m trong bản đồ. Tránh tâm công trình gần hơn 115m từ các vị trí UAV khởi tạo; các tâm công trình cách nhau ít nhất 120m; không chặn biên bản đồ. Tạo lại khi reset world.
- 5 blackout hình thoi với Manhattan radius 3 ô, tâm random trong ô có chỉ số 3..16. Không trùm vị trí ban đầu của UAV; tâm không trùng, nhưng *diện tích blackout có thể chồng lên nhau*. Tạo lại khi reset.
- GCS **cố định (0,0,0) m**; là trạm mặt đất, không di chuyển, không phải UAV thứ bảy. TX power=0.1W, multi-hop GCS vẫn chạy, PEER app dissemination OFF.
- Spawn UAV cố định: `(90,110,50)`, `(210,140,50)`, `(330,110,50)`, `(450,140,50)`, `(570,110,50)`, `(690,140,50)` m. Không xuất phát từ GCS.
- DS, shield 66 candidates, v_max 15m/s, a_max 5m/s², d_safe 50m, MAC/PHY, reward coefficients giữ từ V157; thành công phải xác nhận **25/25 target hiện thời tại GCS**.

## Thiết kế runtime

- `GPUWorldV80Params.from_yaml` kiểm tra chặt mode V230 vs V157.
- Per-world flat Warp buffers cho building/blackout; mỗi world một bản đồ, không copy chung. `reset(done mask)` chỉ thay hình học world kết thúc; dùng seed + env index + episode index cho random có thể tái lập trên cùng backend. CPU generator dùng RNG riêng, không tuyên bố bitwise CPU–GPU geometry parity.
- Cả PHY (blackout + building loss), observation radio, camera occlusion, candidate safety và backup lookahead đều được truyền stride để chỉ đọc geometry đúng world.
- `target_legal_mask[E,400]` giúp target placement và legal coverage theo world. Giữ `self.legal` legacy của V157; V230 use all-grid pool + per-world masking trong Warp reset.
- Reward/termination, GCS delivery metrics, heldout evaluator, `full25_success`, ranking, DS ignorance monitor dùng `num_targets` thực tế.

## Kiểm thử và giới hạn

- `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v230_randomized_scenario.py`
- Sandbox Warp CPU chạy được reset, step, selective reset, kiểm geometric invariants, PHY NumPy reference, sensor/DS observer; V157 legacy step giữ nguyên.
- Không có CUDA driver trong Sandbox nên **chưa xác minh GPU training/throughput, paired CPU/GPU full parity hay khả năng hoàn thành 25/25 target**.
- 25 targets + 10 buildings + 5 blackout + GCS ở góc có thể làm nhiệm vụ khó hơn rất nhiều; cần feasibility witness và Val/Test nhiều seed trước khi dùng kết quả trong paper.
- Actor chỉ nhận observation của V157; không có bản đồ vật cản thật đưa thẳng vào Actor. Shield vẫn là supervisor dùng hình học đầy đủ.
- Zoom/gimbal **không thuộc V230** và không được thêm learned action; mã legacy CPU-only cũ chưa xóa vì việc xóa sẽ đụng các nghiên cứu lịch sử.
- Bài test legacy `mission_v80_shield.py <= 500 lines` đã fail ngay trên V229 (file 549 dòng); không chỉnh tiêu chuẩn gate để giả vờ PASS.
