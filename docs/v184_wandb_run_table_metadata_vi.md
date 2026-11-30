# V184 — sửa cột metadata W&B đang hiển thị `-`

## Nguyên nhân xác nhận bằng API

Run W&B `v1767ad3ed22d163` là phiên **V183 Kaggle**; `run.metadata.git.commit=e84bb590861a20814abf2e81783d09d40d6df589`, `program=/kaggle/working/uav_network_v183/scripts/gpu/v176_tracking.py`. Trạng thái khi điều tra: `running`.

- W&B V183 ban đầu đã log `config.algorithm=matd3`, `config.envs=4096`, `config.target_train_episodes=20000`, `summary.train/training_episodes_completed`, `summary._runtime`, nhưng **không tạo** `config.kaggle_account`, `config.kaggle_url`, `summary.Episodes`, `summary.Runtime`.
- Đợt backfill 99 run trước đã **bỏ qua run còn đang chạy**. Với run đang chạy, thử ghi `summary.Episodes` / `summary.Runtime` qua Public API chỉ có tác dụng ngắn hạn; sau khi tracker tiếp tục ghi metrics, các summary keys bị mất. Đây là vấn đề nhiều writer, không phải thiếu metrics từ simulator.
- Đã ghi và đọc lại thành công **run.config** `kaggle_account=ewklfjala`, `kaggle_url=https://www.kaggle.com/code/ewklfjala/notebook098fe7f68b`, và `runtime.algorithm/num_envs` cho run đó. URL căn cứ trên link người dùng cung cấp và xác minh run đang chạy source V183 trên Kaggle. **Không restart V183**, không can thiệp trainer đang chạy.

## V184 thay đổi chính xác

- `scripts/gpu/v176_tracking.py`: tracker chính tự ghi `config.runtime` (algorithm, num_envs, target), `config.kaggle_account/kaggle_url` nếu được cung cấp; ghi đồng thời `summary.kaggle_account/kaggle_url`, và đặt `summary.Episodes`/`episodes_completed` từ **đếm episode huấn luyện đã hoàn thành thật**. `Runtime` dùng monotonic clock của tiến trình tracker, cập nhật sau mỗi 30 giây, không lấy ETA/ước lượng. Không dùng các kết quả test/final chưa tồn tại.
- `scripts/gpu/v176_deferred_launch.py`: forward đúng các tham số Kaggle từ notebook vào tracker. CLI trên Vast không cần các trường này và vẫn hoạt động.
- Notebook `UAV_V184_E4096_B8192_R500K_KAGGLE_METADATA.ipynb`: gắn Kaggle URL/Account của người dùng, giữ replay auto 500k FP32, E4096/B8192 và GPU0 Warp/GPU1 PyTorch. Bản trong Downloads đặt `RUN_FULL_FLOW=False` để không tự chạy trùng phiên V183 đang hoạt động; chỉ bật khi tạo **run mới**.
- Frozen scenario, MATD3/MASAC algorithms, YAML và các reward, network, observation tensors không đổi.

## W&B Runs Table cho **run V183 đang chạy**

Mở `Columns` trong bảng và chọn đúng nguồn trường:

| Cột cần xem | Nguồn đúng của V183 đang chạy | Ghi chú |
|---|---|---|
| Kaggle Account | `Config → kaggle_account` | Đã backfill và đọc lại |
| Kaggle URL | `Config → kaggle_url` | Đã backfill và đọc lại |
| Algorithm | `Config → runtime.algorithm` hoặc `Config → algorithm` | Có sẵn |
| Num environments | `Config → runtime.num_envs` hoặc `Config → envs` | Có sẵn |
| Episode progress | `Summary → train/training_episodes_completed` | Số đã hoàn thành thực, cập nhật khi train |
| Goal episodes | `Config → target_train_episodes` | 20000 |
| Runtime | System run Runtime hoặc `Summary → _runtime` | Giá trị giây do W&B tự đo, không phải `summary.Runtime` custom |

**Giới hạn:** V184 **không tự động sửa** tiến trình V183 đã khởi tạo từ SHA V183. Các cột custom `Episodes`, `Runtime` của V183 có thể vẫn là `-`; dùng cột gốc ở trên để theo dõi trong lúc chạy. Không khởi chạy lại 20.000 episodes chỉ để đổi cách hiển thị metadata.

## Kiểm chứng

Chạy `pytest tests/test_v184_wandb_run_table_metadata.py` (metadata provenance, invalid links, episode arithmetic, timer, CLI forward, mock W&B config/summary, notebook compile) và full CPU regression. Không tuyên bố V184 đã được Kaggle chạy full.
