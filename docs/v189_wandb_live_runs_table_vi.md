# V189 — W&B Runs Table dùng metric live thay vì các alias Summary đã đứng

**Link Saved View:** https://wandb.ai/truongdaoanhduy-uit/uav_search_target?nw=1hv0rl90i9h

**Kết quả audit run thực tế V183** `v1767ad3ed22d163`:

- Khi kiểm tra, `summary.train/training_episodes_completed=12288`, `summary.time/vector_step=3100` và `_runtime` ~5.534 giây, xác nhận training vẫn phát log vào W&B.
- Tuy nhiên alias Summary `Episodes="4096 / 20000"`, `Runtime="35m 27s"` vẫn đứng do ghi một lần từ ngoài vào run V183 đang hoạt động.
- Commit của tiến trình Kaggle thực tế là `e84bb590861a20814abf2e81783d09d40d6df589` (V183) và tracker `scripts/gpu/v176_tracking.py`, **không phải** bản V184/V188 đã cải thiện metadata sau đó.
- `train/episode_return_mean` có dữ liệu thật (latest lúc kiểm tra -121.78). `validation/return/mean` và `test/return/mean` chưa có vì V183 dùng deferred Val100/Test1000 sau training.
- FASTGRID run `59042708` dùng `gpu_eval_periodic/mean_return` và `gpu_final/mean_return`, hai namespace khác với V183.

**Không sửa original Personal Workspace** `nwusertruongdaoanhduy`, do `wandb_workspaces.Workspace.from_url()` trả `UnsupportedViewError` cho `nwuser*`. Browser connector không có originating browser context. Vì vậy V189 tạo một Saved View riêng, `RunsetSettings(query='')`, 15 pinned columns gồm native train/val/test return, summary `_runtime`, số episode thực, FASTGRID legacy eval, status, algorithm, envs và Kaggle URL. Không thay đổi nguồn training hay overwrite Summary.

**Để sửa ngay trong Personal Workspace**: mở URL original `/table?nw=nwusertruongdaoanhduy`, nhấn **Columns**, bật những cột nguồn Summary:

- `train/training_episodes_completed`
- `_runtime`
- `train/episode_return_mean`
- `validation/return/mean`
- `test/return/mean`
- `gpu_eval_periodic/mean_return` (FASTGRID cũ)
- `gpu_final/mean_return` (FASTGRID cũ)

Tắt/ẩn `Episodes` và `Runtime` alias cũ nếu gây hiểu nhầm; dùng browser refresh để nhận các giá trị W&B mới khi nguồn log cập nhật. `Saved 1 week ago` trên title là mốc lưu bố cục, không phải khẳng định lần cuối training log. W&B `_runtime` là thời gian tính đến khi Summary được cập nhật, **không phải đồng hồ wall-clock chạy từng giây**.

**EVAL episodic reward:** Cột `validation/return/mean` được tạo sẵn nhưng **không thể có số** trước khi deferred evaluator chạy. Tuyệt đối không lấy training reward làm giá trị EVAL.
