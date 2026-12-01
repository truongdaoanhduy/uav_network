# V194 — File Kaggle UI Run All: shared actor + 2-GPU checkpoint EVAL

## Tải file

- Trong repo: `notebooks/UAV_V194_KAGGLE_UI_FULLFLOW_SHARED_MATD3_DUAL_GPU8192.ipynb`
- Trên máy Sandbox: `/home/aduy/Downloads/UAV_V194_KAGGLE_UI_FULLFLOW_SHARED_MATD3_DUAL_GPU8192.ipynb`
- File `.ipynb` thật, nbformat v4.5, có metadata/cell IDs để Import Notebook trong Kaggle UI.

Source huấn luyện là nhánh V193 `experiment/v193-dual-gpu-8192-checkpoint-pool-20261201`, SHA **`0597652170a33df120462c9bb2b7e9def811e615`**. Notebook *verify strict SHA* trước khi chạy. V194 là wrapper UI dùng source V193, không sửa thuật toán hoặc frozen scenario.

## Dùng trên Kaggle UI

1. Kaggle → New Notebook → **File → Import Notebook**, chọn file `.ipynb` trên.
2. Settings: **GPU T4 ×2**, bật **Internet ON** (cần clone GitHub, W&B/HF).
3. Add-ons → Secrets: thêm `WANDB_API_KEY`, `HF_TOKEN`, bật access cho notebook. Notebook không ghi/hiển thị token.
4. Nhấn **Run All** (hoặc Save Version → Save & Run All). Cờ `RUN_FULL_FLOW=True` đã bật, không cần tự chỉnh trong code.
5. Theo dõi output, Kaggle Output `/kaggle/working/uav_v194_fullflow_runs`, W&B project `truongdaoanhduy-uit/uav_search_target` và HF dataset `duy95/uav-search-diagnostics`.

## Quy trình 100% (nếu phần cứng/quota cho phép)

- Preflight 2 CUDA GPUs, 500k replay FP32 (RAM hoặc mmap disk), PyTorch/Warp cross-GPU transfer, SHA pins và CPU contract tests.
- TRAINING 20.000 episodes, E4096/B8192, seed44, MATD3 với shared actor 6 UAV, đúng 2 continuous XY actions, snapshots actor mỗi 100 vector steps.
- Paired deterministic Val100 trên tất cả actor checkpoints → chọn best chỉ theo paired validation → Test1000 chỉ ở best.
- **Pool EVAL mới:** 2 GPU đồng thời, mỗi GPU 4.096 allocated worlds. GPU0 ckpt1–40, GPU1 ckpt41–80, mỗi checkpoint có **100 completed episodes**; wave tiếp theo cho ckpt81+. Trong mỗi GPU dư 96 slots nếu chứa 40×100; **pool là UNPAIRED** và không được dùng chọn best.
- TRAINING raw per-completed-episode, reward mỗi vector step, optimizer mỗi update và EVAL/TEST full individual rows vào JSONL HF ZIP SHA immutable; W&B render TRAINING/EVAL và `diagnostic/unpaired_pool/*` riêng.
- `result.dual_gpu_pool.jsonl` lưu toàn bộ per-checkpoint 100 episodes, GPU/index/local/global env IDs, done steps, termination masks, SHA checkpoint.
- `V194_FULLFLOW_VERIFIED_SUMMARY.json` chỉ được tạo khi các tiêu chí đầy đủ PASS. Nếu lỗi: `V194_last_error.json`, `V194_fullflow_*.log`, `supervisor_result.json` cho tra cứu.

**Giới hạn:** Kaggle GPU time quota, 2×T4 VRAM 16GB từng GPU, disk và session timeout không được bypass. Nếu session mất trước khi train xong, actor-only bank không chứa optimizer/replay/world RNG để resume training bit-exact. Nếu cần test lâu trên Vast.ai, thuê **một instance với cả 2 GPU CUDA trên cùng host** để smoke cả GPU0+GPU1, sau đó mới tin cậy fullflow.

## Kiểm thử hiện có

- Kaggle notebook được xác minh nbformat 4.5 và mỗi cell Python biên dịch được.
- Unit tests kiểm `RUN_FULL_FLOW=True`, commit SHA pinned, Kaggle secrets, fullflow CLI flags, 2-GPU preflight, 500k replay.
- Unit tests giả lập đầy đủ Test1000/pool và trường hợp missing metrics, wrong GPU/slot, unpaired selection flag, W&B/HF offline, rerun trùng folder.
- Toàn bộ V193 pool tests đã PASS CPU. **GPU dual-Warp concurrent smoke chưa chạy** (Sandbox hiện không có CUDA). Đây là điều kiện cần khi sử dụng Vast.ai/Kaggle GPU thật, không được ghi là PASS chỉ vì CPU tests.
