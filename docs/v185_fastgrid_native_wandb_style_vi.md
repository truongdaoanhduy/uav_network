# V185 — Khôi phục đúng cách plot của FASTGRID, giữ metric V183 mới

## Nguồn đối chiếu chính xác (không suy đoán từ ảnh)

- W&B reference run: `59042708`, `MATD3-NOORACLE-POSTERIORONLY-MAP1000-H256x256-TX06-E4096-U4-B8192-S44-FASTGRID`, commit ghi trong chính config run: `12bf3eadc29b53596e19a93e0169f2fbd76671b1`.
- GitHub file lịch sử: `uav_network/experiments/wandb_native_paper_workspace.py` của commit đó.
- Trong code gốc: `wr.LinePlot(... smoothing_type='average', smoothing_factor=21 (train) / 5 (eval), smoothing_show_original=False, groupby_rangefunc='none', max_runs_to_show=1, line_widths={run_id:key:1.6})`, EVAL là từng `LinePlot`; TEST dùng `wr.ScalarChart`.
- Trục X gốc `episode/index` (train) và `gpu_eval_periodic/checkpoint_global_step` (eval), nhưng hai series này KHÔNG tồn tại ở V183. Các metric mới dùng `time/true_transitions` mà `scripts/gpu/v151_tracking.py` thực sự ghi và định nghĩa làm step metric, nên không bê nguyên trục cũ.

## V185 Saved View

- URL: `https://wandb.ai/truongdaoanhduy-uit/uav_search_target?nw=27nxknsmj9l`, view riêng do chúng ta tạo (không phải Personal Workspace).
- Run: `v1767ad3ed22d163`, MATD3 V183; màu hồng, 3 cột, 2 hàng/trang.
- TRAINING: 73 panel từ tất cả metric có sẵn (`train`, optimizer, reward, safety, resources, termination, time) + các số model; moving-average 21 theo source FASTGRID.
- EVAL: 61 panel, mỗi metric `validation/<measure>/{mean,iqm,median,std}` riêng + evaluation episodes, moving-average 5 theo source FASTGRID. Trống trước khi validation deferred ghi dữ liệu thực — KHÔNG tạo đường giả.
- TEST: 61 scalar panel metric `test/<measure>/{mean,iqm,median,std}` + evaluation episodes. Trống trước khi Test1000 thực thi.
- Không sửa code learner, rewards, scenarios, raw JSONL, checkpoint, W&B history hoặc Kaggle job. Smoothing chỉ tác động biểu đồ.
- `scripts/maintenance/v185_fastgrid_native_wandb_style.py --apply` sẽ cập nhật lại **đúng saved view này** sau khi xác thực tên, entity, project. Không tự động can thiệp vào view người dùng khác.

**Lưu ý khoa học:** FASTGRID năm 2026-11 dùng kịch bản và sensor khác; không coi metric ở hai run là tương đương chỉ vì panel nhìn giống nhau. V183 không ghi từng tập AUC giống FASTGRID; không vẽ AUC giả.
