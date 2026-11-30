# V186 — Sửa dashboard TRAINING / EVAL / TEST (giữ dữ liệu thật)

## Tái hiện lỗi từ ảnh người dùng và API W&B

- W&B Saved View: `https://wandb.ai/truongdaoanhduy-uit/uav_search_target?nw=27nxknsmj9l`
- Run đang theo dõi: `v1767ad3ed22d163`, V183, MATD3, E4096, mục tiêu Train20k/Val100/Test1000.
- Ảnh lỗi: TRAINING toàn đoạn thẳng/gãy khúc; EVAL chỉ một ô `Evaluation Episodes = 0`; TEST nhiều `ScalarChart = 0`.
- Khi kiểm tra, **không có bất kỳ `validation/*` hay `test/*` metrics** trong `run.history_keys` hoặc `run.summary`; vì vậy ô 0 không phải kết quả đánh giá.
- Hệ thống V183 `scripts/gpu/v176_deferred_launch.py::plan()` đặt `--validation-every-episodes 0`, `--eval-episodes 0`, `--no-save-validation-snapshots`, ghi **actor-only checkpoint mỗi 100 vector steps**. Sau khi trainer kết thúc, evaluator mới thực hiện **Val100 trên mỗi actor snapshot**, chọn checkpoint tốt nhất theo validation, và **Test1000 duy nhất**. V183 không làm periodic validation online như FASTGRID.
- Kiểm tra mật độ số điểm W&B qua `run.history(keys=[metric],samples=1500,pandas=False)`:
  - training episode return/discovery/delivery: **2 điểm**
  - reward trace: **~230–240 điểm**
  - critic loss: **~900–950 điểm**
  - GPU usage: **≥1000 điểm lấy mẫu**
- FASTGRID reference run `59042708` dùng các key `training/*` và `gpu_eval_periodic/*` cùng native W&B LinePlot; chỉ học cách vẽ, không tráo dữ liệu khác kịch bản.

## Fix applied to W&B Saved View

Code: `scripts/maintenance/v186_wandb_truthful_train_eval_test.py`; không sửa source simulation hay learner.

- TRAINING: 73 panel đang có. Chỉ dùng các metrics hiện có, x=`time/true_transitions`. Với nhóm chỉ 2 điểm, **không smoothing** (không tạo đường giả). Reward trace dùng moving-average khoảng 11; optimizer khoảng 21; resource tối đa 7; thay `point_visualization_method='sampling'` thành `bucketing-gorilla` để giữ nhiều dao động thật hơn. Dynamic windows được xác định từ history sampled counts; không tin nhầm W&B `typeCounts` là số điểm đầy đủ.
- EVAL: giữ **60 native LinePlots** đại diện cho `validation/<metric>/{mean,iqm,median,std}`; bỏ ScalarChart `validation/evaluation_episodes = 0` khi chưa có log. Thay bằng một MarkdownPanel báo đang chờ measured Val100. Các đường sẽ hiện khi evaluator post-training gửi log có thật.
- TEST: bỏ **61 ScalarChart giả 0** khi `test/*` chưa tồn tại. Hiện một MarkdownPanel `Not run yet (no result, not zero)`. Khi `test/*` đã thực sự xuất hiện, chạy lại script `--apply` để thay note bằng ScalarChart từ **những khóa thực có**, không tạo card cho khóa thiếu.
- Giữ 3 section, màu hồng và layout 3 cột × 2 hàng; chỉ đổi Saved View do assistant đã tạo, không đụng các Personal Workspaces, không ghi đè metrics gốc.

## Chạy lại dashboard khi EVAL/TEST thật đã xuất hiện

```bash
cd /home/aduy/Documents/NCKH/UAV_V170_FINAL_REAUDIT_20261130/source
/home/aduy/miniconda3/bin/python scripts/maintenance/v186_wandb_truthful_train_eval_test.py --apply
```

Script tự fetch run và chỉ hiển thị Test ScalarChart sau khi có key `test/*`; không chạy evaluation. Nếu run Kaggle kết thúc mà vẫn **không có `validation/*`**, kiểm tra `post_training.stdout.log`, `supervisor_result.json` và trạng thái upload/đồng bộ tracker; không thể vẽ EVAL khi không có dữ liệu.

## Verification

- Unit tests: sparse/dense adaptive smoothing, full validated dashboard schema, 60 EVAL LinePlots, no fake zero, pending-to-measured Test ScalarChart, sample-count provenance.
- Saved View được cập nhật qua W&B authenticated SDK và đọc ngược lại: **73 / 61 / 1 panels**, MarkdownPanel cho pending EVAL và TEST, 0 ScalarChart test khi không có dữ liệu, `bucketing-gorilla`, reward smoothing=11, critic smoothing=21.
- Chỉ thay cách vẽ; **không chạy lại training**, không chỉnh reward, kịch bản, checkpoint, jsonl, source `research/zhang_xue`.
