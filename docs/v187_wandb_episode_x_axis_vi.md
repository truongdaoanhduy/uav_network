# V187: FASTGRID chính xác, trục TRAINING Episode

## Code nguồn đã kiểm chứng

- Run reference FASTGRID: `59042708`, source SHA `12bf3eadc29b53596e19a93e0169f2fbd76671b1`, file `uav_network/experiments/wandb_native_paper_workspace.py`.
- Historical `make_line(...,phase='train')` dùng `x='episode/index'`, title `Training Episode`, smoothing `average(21)` và từng metric một native `LinePlot`; periodic EVAL dùng `gpu_eval_periodic/checkpoint_global_step` (transitions), TEST `ScalarChart`.
- V183 run `v1767ad3ed22d163` KHÔNG log `episode/index`, mà `scripts/gpu/v174_tracking.py::metrics()` ghi `time/train_episodes` **ở cùng dòng với progress/training metrics**. Đã kiểm tra W&B history API trực tiếp: 6 metric return/discovery/delivery/coverage trên đều có episode chính xác `4096` và `8192`; không cần nội suy.

## Chỉnh dashboard hiện hành

View: `https://wandb.ai/truongdaoanhduy-uit/uav_search_target?nw=27nxknsmj9l`.

- 6 panel đầu tiên TRAINING hiển thị các chỉ số khoa học: Return, local target discovery %, GCS delivery %, coverage %, GCS-delivered coverage %, legal team coverage %. **Trục X thật `time/train_episodes` và label Training Episode.**
- Mọi metric khác từ `train/*`, `safety/*`, `termination/*` do progress JSONL phát ra sử dụng episode X thật. 2 điểm chưa thể tự biến thành đường mịn; giữ `smoothing_type='none'` cho nhóm thưa; dùng moving average theo mật độ thực tế cho nhóm có nhiều mẫu.
- Những metric `reward_trace/*`, `optimizer/*`, `resources/*` không có episode trên từng dòng W&B (đã xác nhận từ history API) nên phải giữ x=`time/true_transitions`; ép episode sẽ làm trống biểu đồ, tự nội suy sẽ là thêm dữ liệu không quan sát được. Tất cả vẫn hiển thị ở phần sau của TRAINING, không bỏ metric.
- Deferred EVAL 60 đường vẫn sử dụng X checkpoint transitions đúng bản V183; `TEST` chỉ hiện thẻ số khi kết quả Test1000 thật tồn tại. Không bịa đường/số liệu giống FASTGRID.
- Không sửa source simulation, reward, MATD3/MASAC algorithms, JSONL huấn luyện, replay, GPU0/GPU1, không khởi động lại Kaggle.

## Kiểm tra

- Tests kiểm tra lựa chọn trục đúng theo namespace của tracker, 6 metric đầu X Episode, optimizer/reward X transitions, đầy đủ EVAL/TEST trạng thái pending, native panel schema.
- Saved View xác thực sau write bằng API, kiểm tra tên metric/trục X của 6 panel đầu và trục các panel còn lại.
