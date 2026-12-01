# V191 — Thu thập dữ liệu TRAINING/EVAL gốc, tự chọn cách vẽ sau

## Phạm vi an toàn

Nhánh: `experiment/v191-raw-first-training-eval-telemetry-20261201`.

V191 chỉ bổ sung khả năng thu thập, lưu trữ, kiểm tra và xuất dữ liệu. **Không thay đổi frozen V157 scenario, PHY/MAC, reward, safety shield, hành động XY, MATD3/MASAC learner hoặc chu kỳ lưu actor 100 vector steps/Val100/Test1000.** Không ghi ngược vào run cũ, không tạo bảng W&B mới.

**Quan trọng:** "Tất cả dữ liệu" trong V191 nghĩa là tất cả kết quả scalar mà pipeline chuẩn hiện tính ở độ phân giải gốc: per-completed-episode metrics, sufficient statistics reward per-vector-step, loss/grad scalar mỗi optimizer update, kết quả từng episode EVAL cho từng actor checkpoint, cùng thông tin gốc và SHA. **Không** ghi tất cả UAV trajectories, DS matrices, packet traces, full replay transitions hoặc raw reward của từng environment ở mỗi vector step. Những thứ này tốn tài nguyên riêng và chưa được cấp phép/benchmark. DS Discovery chỉ được tính khi episode hoàn thành, không có DS discovery tại *mọi* vector step.

## Các loại data thật được thu thập

| Luồng JSONL | Độ phân giải GỐC | Nội dung | Destination |
|---|---|---|---|
| `result.episodes.jsonl` | Mỗi completed episode, không bỏ mẫu | `episode_index`, `env_id`, `vector_step`, `policy_version`, termination mask và 15 metric return/Discovery/Delivery/Coverage/Battery/DS/Safety | HF original immutable ZIP |
| `result.reward.jsonl` | Mỗi vector step của **4.096 envs** | Count, sum, sum-of-squares, min, max, negative count reward (đủ tái tính mean/std mọi nhóm vector steps) | HF original immutable ZIP |
| `result.optimizer.jsonl` | **Mỗi learner.update()** | Mỗi scalar loss/gradient có thật, update index, vector step; field không có thì không tự điền zero | HF original immutable ZIP |
| `result.progress.jsonl` | Định kỳ 100 vector steps và cuối | Số episode hoàn thành, reward mean, counter safety/termination và tiến độ | HF original immutable ZIP |
| `result.validation.jsonl` | **Mỗi actor snapshot** (100 vector steps và initial/final) | Val100 mean/median/IQM/std, **100 bản ghi từng world**, paired seed bank, actor SHA | HF original immutable ZIP |
| `result.test.jsonl` | Final held-out best-only | Test1000 per-episode values, best checkpoint provenance; không dùng chọn model | HF original immutable ZIP |
| `result.episode_windows.jsonl` | Một vài điểm convenience | Precomputed 32/64/128; chỉ để xem nhanh, có thể bỏ qua hoàn toàn | HF/W&B derived |

Mọi archive có SHA256 ZIP, manifest SHA256 của JSONL và byte offsets không chồng lấn; process theo mỗi stream, test thiếu bản ghi hoặc sai metric thì FAIL CLOSED.

## Hướng dẫn sử dụng: không cần GPU, không train lại

Notebook Kaggle V191 nằm ở:

`/home/aduy/Downloads/UAV_V191_E4096_B8192_R500K_T4X2_RAW_FIRST_ALL_METRICS.ipynb`

Đặt `RUN_FULL_FLOW=False` để xem plan an toàn, chỉ sau GPU smoke & kiểm tra W&B/HF mới bật True. V191 plan **explicitly** bật `--episode-raw-logging`, `--forensic-reward-log`, `--forensic-optimizer-log`, Val100/actor snapshots/held-out Test1000. Dữ liệu gốc ở HF `duy95/uav-search-diagnostics` và trên Kaggle output run folder. Đối với V183 cũ (đã hoàn thành), dữ liệu EVAL vẫn có thể tái tạo nhưng **raw completed TRAINING episodes chưa lưu đầy đủ**: không thể dựng 625 điểm giả rồi xem là có đo thực tế.

Khi một **run mới V191** đã hoàn thành, dựng lại từ Hugging Face (chọn riêng cửa sổ và cách lấy mẫu):

```bash
python scripts/gpu/v191_rebuild_all_plots.py \
  --hf-run-id <NEW_V191_RUN_ID> \
  --out /tmp/v191_run_analysis_1 \
  --episode-windows 32,64,128,48,100 \
  --episode-samples 1,32,64,128 \
  --step-windows 1,4,16 \
  --optimizer-windows 1,8,32 \
  --eval-smoothing 1,5,11
```

Nếu còn local raw data từ Kaggle/Vast:

```bash
python scripts/gpu/v191_rebuild_all_plots.py \
  --raw-dir /kaggle/working/uav_v191_runs/<run-folder> \
  --out /kaggle/working/analysis_v191_1 \
  --episode-windows 64 \
  --episode-samples 32 \
  --step-windows 8 \
  --optimizer-windows 16 \
  --eval-smoothing 1
```

**Đổi lựa chọn**: Chạy lại lệnh với các giá trị khác và **một thư mục `--out` mới**. Không train lại, không truy cập CUDA, không ghi đè dữ liệu gốc, không chỉnh W&B. Muốn update Personal Workspace W&B sau đó thì dùng script selector riêng, sau khi xác nhận nguồn metric tồn tại.

### Kết quả được tạo trong `--out`

- `episode_samples.jsonl`: episode **thực** tại 1,32,64,96... (tuỳ `--episode-samples`), **KHÔNG phải** trung bình;
- `episode_windows.jsonl`: Mean + std theo nhóm completed-episode liên tục; lưu `count` để thấy nhóm cuối có thể nhỏ;
- `reward_step_windows.jsonl`: Mean/std reward từ tổng quan sát env-step, không phải episode return;
- `optimizer_windows.jsonl`: Mean/std + `valid_n` mỗi metric update (actor_loss không được ngụy tạo ở step không actor update);
- `validation_checkpoints.jsonl`, `validation_episodes.jsonl`: **tất cả** EVAL điểm thật và từng episode;
- `validation_display_smoothing.jsonl`: các MA1/MA5/MA11 được gắn nhãn **DISPLAY_ONLY**, không phải phép đo bổ sung;
- `test_checkpoints.jsonl`, `test_episodes.jsonl`: kết quả Test1000 từng episode;
- `COMPLETE.json`: SHA256 input/output và audit counts; **không có `COMPLETE.json` nghĩa là kiểm tra thất bại/chưa hoàn tất**.

## Các gate kiểm tra bắt buộc

- 100% raw completed episodes được đánh index 1..N liên tục; raw EVAL Val100/ Test1000 mỗi checkpoint có đúng N episode và mean khớp với raw.
- Reward journal không thiếu/nhảy vector step; số transitions khớp `envs * vector_steps` và progress cuối.
- Optimizer journal không thiếu/nhảy `optimizer_step`, update cuối ở terminal vector step; so khớp `result.json` khi có.
- HF ZIP và raw JSONL SHA/offset khớp. Không công bố `COMPLETE.json` nếu fail.
- Khi nào muốn so sánh như FASTGRID, phân biệt **episode sample mỗi 32** (một episode có thật) với **window mean32** (trung bình 32 episode), và moving average của 21 điểm (chỉ hiển thị).
- CPU synthetic và read-only audit Val100 V183 đã kiểm tra logic; GPU 4.096 fullflow **chưa chạy** trong bản vá này. Cần smoke test thật trước khi training tốn chi phí.

## Code và nguồn sự thật

- Online: `scripts/gpu/run_v151_episode_rollout.py`, `v190_episode_observability.py`, `v138_forensic_journal.py`, `episode_metrics_v87.py`, `v176_deferred_launch.py`, `v176_deferred_eval.py`.
- Immutable mirror: `v151_tracking.py`, `v174_tracking.py`, `v176_tracking.py`.
- Offline: `v191_hf_raw_restore.py`, `v191_telemetry_reducers.py`, `v191_eval_reducers.py`, `v191_rebuild_all_plots.py`.
- Old FASTGRID/V9: `uav_network/experiments/tracking.py` + `convergence_logging.py` tại commit V9 `1346ad47bf7ab711e9d16fb0270c72ba7c52d330` và FASTGRID `12bf3eadc29b53596e19a93e0169f2fbd76671b1`.
