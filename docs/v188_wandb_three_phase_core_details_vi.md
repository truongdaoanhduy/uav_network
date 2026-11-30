# V188 — W&B TRAINING / EVAL / TEST: 6 metric chính và đủ metric chi tiết

## Mục đích

User yêu cầu từ dashboard V187: giữ **đúng 3 phần TRAINING, EVAL, TEST**, mỗi phần ưu tiên 6 KPI nghiên cứu UAV Network ở trang đầu; toàn bộ metrics còn lại để phần chi tiết (không bỏ số liệu). Học bố cục FASTGRID theo GitHub commit `12bf3eadc29b53596e19a93e0169f2fbd76671b1` nhưng giữ namespace W&B V183 và không sửa kịch bản MATD3.

- Saved View: https://wandb.ai/truongdaoanhduy-uit/uav_search_target?nw=27nxknsmj9l
- Source run: `v1767ad3ed22d163` (V183 MATD3)
- Script: `scripts/maintenance/v188_wandb_core_detail_dashboard.py`

## TRAINING — 6 KPI chính, trục X là episode thực

1. `train/episode_return_mean` — return mean
2. `train/local_target_discovery_pct_mean` — local target discovery (%)
3. `train/delivery_pct_mean` — delivery to GCS (%)
4. `train/coverage_pct_mean` — map coverage (%)
5. `train/full15_success_rate` — full15 success (fraction 0–1)
6. `train/safety_failed_rate` — safety failure (fraction 0–1)

Sau 6 panel có heading **CHI TIẾT** và đủ các metric còn lại. Số lượng W&B trong lần cập nhật V188: **62 time-series + 11 model scalar = 73 metric**, thêm 1 Markdown heading → 74 panel. Metric progress dùng `time/train_episodes`; optimizer/reward/resources dùng `time/true_transitions` khi không có episode đồng bộ cùng dòng. Smoothing dựa trên mật độ đo thật, không làm mượt cứng 21 điểm khi chỉ có 2 điểm.

## EVAL — 6 KPI chính, theo checkpoint đã đo

1. `validation/full15_success/mean`
2. `validation/gcs_delivery_pct/mean`
3. `validation/team_coverage_pct/mean`
4. `validation/return/mean`
5. `validation/local_target_discovery_pct/mean`
6. `validation/safety_failed/mean`

Phần chi tiết vẫn bao gồm **toàn bộ** các metric khác (`mean`, `IQM`, `median`, `std` cho 15 phép đo) và `evaluation_episodes` chỉ khi có log thật. Hiện V183 là *deferred evaluation*: Val100 thực hiện sau training, W&B chưa có `validation/*`, nên hiển thị thông báo trạng thái, 60 panel line plot dự kiến vẫn đang trống. **Không hiển thị số 0 như kết quả đo.**

## TEST — 6 KPI chính sau khi Test1000 hoàn tất

1. `test/full15_success/mean`
2. `test/gcs_delivery_pct/mean`
3. `test/team_coverage_pct/mean`
4. `test/return/mean`
5. `test/local_target_discovery_pct/mean`
6. `test/safety_failed/mean`

Sau khi có kết quả test thật, chạy lại script `--apply`: 6 KPI xuất hiện đầu tiên dưới dạng ScalarChart, mọi trường khác (IQM, median, std, DS, battery, length...) ở mục chi tiết. Khi chưa có `test/*`, chỉ hiển thị Markdown note để ngăn W&B hiển thị zero giả. Không chạy test giả lập trên số liệu training; không thay đổi thuật toán hay benchmark.

## Kiểm chứng

- Bản V188 đã được `--apply` vào **đúng** Saved View trước đó; `Workspace.from_url()` xác nhận 3 section, 74 / 62 / 1 panel, 6 metric core đúng thứ tự, trục episode cho 6 training panels, 60 eval charts, không tạo test scalar khi chưa có số liệu.
- Unit tests có tình huống EVAL/TEST chưa chạy, partial/complete test metrics, bảo toàn đủ 61 metric test, không trùng key, không mất các metric nguồn.
- Source scenario frozen, actor/critic, reward, communication, Warp, Kaggle training và W&B raw metrics **không thay đổi**.

### Cập nhật dashboard khi kết quả mới được ghi

```bash
cd /home/aduy/Documents/NCKH/UAV_V170_FINAL_REAUDIT_20261130/source
/home/aduy/miniconda3/bin/python scripts/maintenance/v188_wandb_core_detail_dashboard.py --apply
```
