# V216 — Thử nghiệm scale observation `[-1,1]` theo Gymnasium / Isaac Lab (RTX 3060 thực)

**Ngày:** 2026-12-02. **Mã nguồn:** nhánh thí nghiệm riêng `experiment/v216-gymnasium-isaaclab-observation-scaling-20261202`, tách từ V215 a36707742e54651c52f68543ba3d3330bb6f8296. **Mục tiêu:** kiểm tra liệu scale observation có giảm bão hòa `tanh` trong MATD3/MASAC vanilla, không can thiệp loss/network/reward/physics.

## Kết luận về các framework tham khảo (đọc nguồn chính thức)

- [Gymnasium RescaleObservation](https://gymnasium.farama.org/api/wrappers/observation_wrappers/): wrapper cố định đưa các observation Box với biên hữu hạn về miền đích. Gymnasium **không tự scale** chỉ vì Box khai báo biên; `NormalizeObservation` là chuẩn hóa theo mean/variance tích lũy và **không** bảo đảm dữ liệu nằm trong `[-1,1]`.
- [Isaac Lab ObservationManager](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.managers.html): có clip/scale **theo từng term** nếu được cấu hình; không bắt buộc tất cả observation có signed [-1,1].
- [Isaac Lab RL RSL-RL](https://isaac-sim.github.io/IsaacLab/main/source/api/lab_rl/isaaclab_rl.html): obs_normalization có thể được cấu hình riêng; không đồng nghĩa với min–max clipping.
- Mã chính thức GitHub: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/wrappers/transform_observation.py), [IsaacLab observation_manager.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/managers/observation_manager.py).
- **Đây là phương pháp dựa trên tài liệu framework, không phải trích dẫn một paper Q1 chứng minh sẽ chữa UAV tanh saturation.** Hiệu quả phải đo trên dữ liệu và tác vụ thực.

## 553 chiều Observation V157: cấu trúc & scale có căn cứ

| Phạm vi | Ý nghĩa | Miền gốc và xử lý |
|---|---|---|
| 0:2 | x,y trên bản đồ 1km | [0,1] → `2x−1` cho cả hai mode |
| 2:4 | vx,vy/v_max | đã [-1,1], giữ nguyên |
| 4,6,11,12,13 | battery, queue, dirty, ACK, routes fraction | [0,1]; `semantic_minmax` dùng 2x−1; centered giữ nguyên |
| 5,10 | radio/route binary | giữ nhị phân, không đổi 0 thành −1 |
| 7:9 | dx,dy tới GCS | đã signed [-1,1], giữ nguyên |
| 9 | encoded alive flag | cờ 0/1, giữ nguyên |
| 14:114 /114:214 | m_T /m_F | [0,1] → 2x−1 cho minmax, giữ nguyên cho centered |
| 214:314 /314:414 | m_U /AoI | [0,1] → 2x−1 cho minmax, **x−1** cho centered (khởi tạo 1 trở thành 0) |
| 414:514 | 100 chiều vị trí one-hot | giữ sparse 0/1, tránh 99 giá trị −1 giả |
| 514:549 | 5 bạn HELLO × 7 chiều | tương đối velocity/vmax có thể ±2, chia 2; distance có thể √2, chia √2; các flag/age giữ nguyên |
| 549 | saved GCS distance (encoder chuyển từ raw[9]) | có thể √2, chia √2 |
| 550:553 | action legality mask | giữ **byte-exact**, không chuyển zero thành âm |

**Nguồn gốc trong source dự án:** `mission_v79_reset_obs.py` + `mission_v89_hello_peer.py` + `actor_adapter.py` trên branch V216, đọc trực tiếp công thức. Theo **phân phối GPU mẫu** (64 worlds×6 UAV, t=0,1,4,12,24,48) chưa phải upper-bound với mọi trạng thái; kiểm thử riêng biên thiết kế + roundtrip.

Không dùng `torch.clamp(-1,1)` cưỡng bức trên mọi feature, không thay Dempster–Shafer, không can thiệp physics; vị trí radio/mask vẫn đúng.

## Hai giả thuyết tách biệt

1. **semantic_minmax:** map 400 chiều dense [0,1] cùng telemetry scalar sang [-1,1], bảo toàn 100 chiều one-hot, không phải `map_affine` V211 (đã scale cả one-hot). Nhưng nhiều đặc trưng zero→−1 có thể khiến vector L2 **tăng**.
2. **semantic_centered:** chỉ đưa trạng thái *chưa biết* và tuổi thông tin *chưa cập nhật* (m_U và AoI, 200 chiều) từ 1→0, giảm bias input và đặc trưng vô ích ban đầu; normalize tọa độ và HELLO đúng biên. Đây là giải pháp **sparse-preserving**, không áp đặt toàn bộ giá trị 0 thành −1.

Bằng chứng từ audit RTX3060 (`REAL_GPU_OBSERVATION_RANGE_64W_49STEPS.json`):
- **t0 L2 mean (**post-correction sample**):** raw 14.6048, semantic_minmax 20.4037, semantic_centered 3.6785.
- **t24 L2 mean (**post-correction sample**):** raw 14.6363, semantic_minmax 20.3715, semantic_centered 4.1313.
- **t24 range:** raw [−1.38686,+1.53281] với ~0.0254% giá trị nằm ngoài, hai mode mới đều [−1,+1] trên mẫu.
- Hiệu quả giảm L2 **không phải bằng chứng hiệu quả return**.

## Đối chứng & khóa baseline

- MATD3/MASAC canonical algorithm **KHÔNG sửa**: `canonical_continuous.py` SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`.
- Frozen V157 scenario **KHÔNG sửa** SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- MATD3 actor/critic LR 3e−4, policy_delay=2, MLP 256×256 ReLU, independent CTDE; MASAC original objective, FP32 full weights/replay/math, E1024, B2048, U4, seed44, replay262144 GPU FP32.
- Cả actor, toàn bộ 6 centralized critics, replay state, snapshot và heldout evaluator **cùng dùng đúng mode**. Không normalize chỉ actor mà quên critic hoặc validation.
- **Control raw V216 parity:** so với V215 raw cùng seed, actor weights step0/100/200 trùng từng tensor và optimizer/reward log JSONL trùng từng byte.
- 240-step bounded có 452 optimizer updates, 0 episode hoàn tất; 1000-step bounded có 3492 optimizer updates và 1024 episode hoàn tất, **không phải 20.000 episode**.
- 100 heldout worlds validation seed144044; không thay reward/movement, không sử dụng Test1000. Khoảng tin cậy ghép cặp trên thế giới **không** đo được độ phân tán 5–10 training seed.

## Bằng chứng kết quả & tái lập

- Bảng kết quả JSON được sinh từ log thực: `REAL_GPU_RESULTS_AND_PAIRED_VAL100.json`.
- Replay/optimizer/reward V216 và checkpoint T200/T1000 trong gói evidence đính kèm; các checkpoint khác vẫn ở Vast.
- Driver/source V216: `scripts/gpu/v216_semantic_scale.py`, `v216_run_scale_gpu.py`, `v216_observation_range_gpu.py`, `v216_eval_scale_val100.py`, `v216_collect_results.py`.
- Không nhầm T200 trên trạng thái khởi tạo cố định với fraction saturation trên replay minibatch.
- Không được promote vào baseline nếu chỉ giảm |z| nhưng Return/Delivery/Coverage kém hoặc T1000 saturation vẫn cao.

### Chạy lại trên Vast (đúng mode được lựa chọn)

```bash
cd /workspace/uav_v216_observation_scaling_20261202
source /workspace/.venv-uav-v211/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=.:research/zhang_xue/src python -m pytest -q tests/test_v216_observation_scaling.py tests/test_v211_fixed_observation_preprocessing.py
PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v216_observation_range_gpu.py
PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v216_run_scale_gpu.py --algorithm matd3 --mode semantic_centered --steps 240 --out /workspace/v216_evidence/NEW_centered
PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v216_run_scale_gpu.py --algorithm matd3 --mode semantic_minmax --steps 240 --out /workspace/v216_evidence/NEW_minmax
```

## ABI audit correction documented

The original V216 experimental scratch run mistakenly scaled encoded index 9, the alive flag, instead of the saved GCS distance in encoded index 549. Its training/logs were moved to `/workspace/v216_excluded_wrong_abi/` and EXCLUDED from performance comparisons. The corrected V216 code keeps 9 unchanged, divides 549 by √2, and preserves action mask 550:553. All final GPU checkpoints use the `_corrected` run directories.

## Kết luận cuối từ 5 Val100 trên GPU RTX3060 thật

Xem `RESULTS_VAL100_AND_TANH.md` và `REAL_GPU_RESULTS_AND_PAIRED_VAL100.json` (đọc raw JSON từ 100 worlds Val seed144044; training seed44):

- **MATD3 `semantic_centered` đúng ABI:** T200 saturation 100% giống raw, nhưng mean |z| giảm từ 7.034 xuống 4.512; Val100 Return −151.117 so với raw −159.737 (+8.620), Discovery/Delivery 33.133% so với 32.733%, Coverage 40.177% so với 38.250%. Khoảng tin cậy paired-world ~95% của ΔReturn [-1.613, +18.853] **bao gồm 0**, nên chưa đủ chứng cứ có cải thiện return tại T200.
- **T1000 (1,024 episode, cùng 3,492 optimizer updates):** centered saturation trên bộ initial worlds 91.67% (raw 100%), mean |z|5.069 (raw9.059), nhưng Val100 Return **−186.385** (raw −159.822); Coverage 34.322% (raw 38.25%). ΔReturn **−26.563**, paired-world CI [−42.185, −10.940] — tác vụ kém hơn rõ trong bộ validation này.
- **MATD3 `semantic_minmax`:** T200/T1000 100% saturation; T1000 mean |z|9.667>raw9.059; Val100 Return T1000 −190.495, Delivery 28.933%, Coverage 31.75% — kém hơn raw.
- **MASAC `semantic_centered` T200:** saturation vẫn 0% như vanilla raw nhưng Val100 Return +35.517 (raw +54.536), Delivery17.60% (raw18.867), Coverage18.662% (raw19.275); không cải thiện.

**Quyết định:** Giữ 100% RAW vanilla baseline, không promote các wrapper scale vào mặc định. V216 đánh dấu `semantic_centered` là *partial numerical mitigation only* ở MATD3 (tanh vẫn 91.67%), không hiệu quả về nhiệm vụ sau T1000; `semantic_minmax` là kết quả âm tính. Dùng để phân tích các giả thuyết và làm ablation trong paper, không làm lời hứa chữa saturation. Chưa có đủ seed, chưa đào sâu 20k training episode, không có Test1000. Các CI trên 100 worlds chỉ conditional trên duy nhất seed training44.
