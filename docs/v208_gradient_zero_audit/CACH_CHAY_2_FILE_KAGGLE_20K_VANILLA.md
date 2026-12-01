# Hai notebook Kaggle 20k episodes, Pure Vanilla, BatchNorm OFF

Các notebook được sinh bởi `scripts/gpu/v208_build_kaggle_notebooks.py` và cung cấp trong thư mục `KAGGLE_UI_NOTEBOOKS/` **ngoài** `FULL_SOURCE_V208/` của gói ZIP. Quy tắc freeze V60 không cho `.ipynb` trong cây source Git. Trong mỗi notebook có các cell: CUDA 2×T4 check → optional load source ZIP Kaggle Dataset (hoặc git clone branch V208) → pip requirements → `RUN_MODE` → log.

Bật Kaggle `Accelerator = GPU T4 x2`; mount chính gói ZIP full release này (Kaggle Add Input) hoặc bật Internet để clone. `EPISODES = 20000` đã mặc định, `RUN_MODE = 'preflight'` nên **không tự train** khi mở notebook. Chọn `PARAM_VARIANT='independent'` hoặc `'shared'` để so sánh bốn nhánh từ 2 notebook MATD3/MASAC. Đổi `RUN_MODE='smoke'` để kiểm thử 240 vector steps trước. Nếu chấp nhận rủi ro và muốn full 20k, đổi `RUN_MODE='train'` và `ACKNOWLEDGE_COLLAPSE_RISK=True`; thêm Kaggle Secrets `WANDB_API_KEY` và `HF_TOKEN`. Không gắn keys vào ZIP.

- MATD3: `KAGGLE_UI_NOTEBOOKS/V208_KAGGLE_UI_MATD3_T4X2_U4_FP32_VAL100.ipynb`
- MASAC: `KAGGLE_UI_NOTEBOOKS/V208_KAGGLE_UI_MASAC_T4X2_U4_FP32_VAL100.ipynb`

Cấu hình CLI tương ứng chính xác:

```bash
python scripts/gpu/v208_20k_vanilla_plan.py --hardware kaggle_2xt4
python scripts/gpu/v208_run_job.py --hardware kaggle_2xt4 --algorithm matd3 --variant independent --mode preflight
python scripts/gpu/v208_run_job.py --hardware kaggle_2xt4 --algorithm matd3 --variant shared --mode smoke
python scripts/gpu/v208_run_job.py --hardware kaggle_2xt4 --algorithm masac --variant independent --mode smoke
# Full run chỉ khi cần, explicit flags:
python scripts/gpu/v208_run_job.py --hardware kaggle_2xt4 --algorithm masac --variant shared --mode train --acknowledge-collapse-risk
```

Ngoài Kaggle 2×T4, 1 GPU Vast dùng `--hardware vast_24gb` (R1M FP32) hoặc `--hardware vast_12gb` (R262144 FP32). Trên RTX3060 đã kiểm tra đường dữ liệu 4-way bằng V206 vanilla có cùng canonical source; 20k V208 chưa benchmark hết E2E.
