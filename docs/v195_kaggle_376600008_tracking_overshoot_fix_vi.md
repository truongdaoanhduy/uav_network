# V195 — Kaggle `376600008` fails after Train20k: W&B completed-episode overshoot

## Bằng chứng gốc (không suy đoán)

- URL user chỉ định: `https://www.kaggle.com/code/ewklfjala/notebook35b9b7e4c7/log?scriptVersionId=376600008`.
- URL Kaggle bị HTTP 404 từ môi trường kiểm toán (không có đăng nhập Kaggle), **không truy cập được Kaggle internal log trực tiếp**.
- W&B run tương ứng, đã có metadata URL Kaggle đó: `truongdaoanhduy-uit/uav_search_target/v1768a9cf239d8fc`, trạng thái `failed`.
- Tải `output.log` thực tế qua W&B API. Tại dòng **297–308**: `scripts/gpu/v176_tracking.py:98 -> scripts/gpu/v184_wandb_metadata.py:38`, exception `ValueError: Invalid training episode count`. Tại dòng **310–335**, `ParameterMirror.finish` gọi lại `once(force=True)` trong `finally` và đụng cùng exception một lần nữa.
- W&B History/Summary báo `train/training_episodes_completed=20030`, target `train_episodes=20000`, `envs=4096`. Các metrics TRAINING đã ghi đến tối thiểu 20030 episodes. **Chưa đủ chứng cứ từ private Kaggle output để khẳng định `result.json` đã hoàn thành checkpoint final hoặc Val100/Test1000.**
- Hugging Face dataset `duy95/uav-search-diagnostics` lưu được nhiều training log shards cho run này (episodes, episode_windows, optimizer, progress, resources, reward), nhưng lúc kiểm toán chưa thấy snapshot actor, Val100 hay Test1000 trên remote của run này.

## Tại sao training vượt 20.000 là hợp lệ?

Trainer tiến mỗi **vector step** đồng thời cho 4.096 envs. Một bước có thể kết thúc nhiều episode; bộ đếm được tăng bằng số completed episodes trước khi vòng lặp quyết định dừng. Do đó `target=20,000` không có nghĩa tuyệt đối đúng 20.000. Mức overshoot tối đa hợp lệ tại một bước là `envs - 1` (trong giả định mỗi env kết thúc tối đa 1 episode/step): giá trị chấp nhận là **0 ... 24.095** cho E4096/Train20000. `20030` hợp lệ.

Đoạn code V194 sai:

```python
not 0 <= value <= target
```

V195 thay thế bằng kiểm tra `target + envs - 1` và vẫn từ chối giá trị âm, NaN, Inf, fractional, bool và vượt giới hạn. Ghi **giá trị thật** `Episodes="20030 / 20000"`, không giả mạo 20.000 hay bớt episode.

## Source fix

- `scripts/gpu/v184_wandb_metadata.py`: `completed_episodes(summary, target, *, envs=1)`, giới hạn hợp lệ tính theo số envs.
- `scripts/gpu/v176_tracking.py`: truyền `envs` thật từ launcher.
- `tests/test_v184_wandb_run_table_metadata.py`: thử nghiệm với `20000`, `20030`, `20418`, `24095`, từ chối `24096` và các giá trị bất hợp lệ, mô phỏng chính `ParameterMirror.publish_table_metadata` của lỗi Kaggle.
- Frozen scenario, optimizer, action XY, physics, reward, shield, model/critic, GPU pool giữ nguyên. Nguồn code V194 cũ trên Kaggle có **vấn đề**; không chỉ rerun cùng notebook cũ mà mong tự hết lỗi.

## Cứu run cũ mà KHÔNG train lại — nếu Kaggle Outputs giữ được Actor Bank

1. Trong Kaggle UI → Version `376600008` → Outputs/Output files, tìm bản `result.json`, `execution_plan.json`, thư mục `actors/`, `actors/manifest.json` và `actor_step*.pt`. **Không xóa phiên chạy cũ trước khi tải những file này**, nếu chúng còn tồn tại.
2. Dùng V195 source đã sửa tracker. Khôi phục thư mục output về cùng đường dẫn gốc hoặc điều chỉnh các tuyệt đối trong `result.json`/`execution_plan.json` một cách có kiểm toán SHA.
3. Kiểm tra `result.json` có `status=="V84_ROLLOUT_COMPLETED"`, `training_episodes_completed>=20000`, `deferred_actor_snapshots_complete==True`. `read_manifest(actors,required_final_step=result["world_steps"])` phải PASS.
4. Nếu các điều kiện đúng, **không train lại**. Chạy các thành phần chỉ EVAL trên GPU như sau (đường dẫn minh họa, đặt theo thư mục output thực):

```bash
python scripts/gpu/v176_deferred_eval.py \
  --result /kaggle/working/uav_v194_fullflow_runs/v176_matd3_s44_<RUN_ID>/result.json \
  --algorithm matd3 --validation-seed 100044 --test-seed 200044 \
  --validation-episodes 100 --test-episodes 1000 \
  --world-device cuda:0 --learner-device cuda:1
python scripts/gpu/v193_dual_gpu_pool_eval.py \
  --actor-bank /kaggle/working/uav_v194_fullflow_runs/v176_matd3_s44_<RUN_ID>/actors \
  --algorithm matd3 --eval-seed 300044 \
  --output /kaggle/working/uav_v194_fullflow_runs/v176_matd3_s44_<RUN_ID>/result.dual_gpu_pool.json
```

**Quan trọng:** `--resume-post-training` trong V194 launcher đang chặn `--parameter-sharing`; không nên dùng cờ này như đường phục hồi tự động cho V192. Các lệnh trên là các evaluator trực tiếp, và kết quả recovered phải được audit nguồn checkpoint và seed trước khi gọi là COMPLETE. Chúng không tự động tái tạo một W&B original run đã FAIL hay hoàn tất toàn bộ HF upload.

Nếu `actors/`/`result.json` không còn ở Kaggle Outputs và Hugging Face không có actor snapshots, **không thể tạo lại trọng số model từ JSONL TRAINING**; khi đó buộc phải training mới bằng bản hotfix V195, hoặc tìm bản backup actor ở chỗ khác.

## Tránh lỗi tương tự

- Kiểm tra `Episodes` thật, cho phép overshoot vectorized hợp lý, không làm chết tracker khi target được đạt.
- Tracker hoạt động xuyên suốt quá trình Val100/Test1000 và two-GPU pool; không được đặt `complete.marker` chỉ vì đủ TRAINING.
- Vẫn cần smoke CUDA thật trước khi nói full flow không còn lỗi, vì đây mới là **một lỗi cụ thể đã xác định và sửa**.
