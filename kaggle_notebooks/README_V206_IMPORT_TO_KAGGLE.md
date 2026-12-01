# 2 file Kaggle UI V206 — ngoài source Git, trong KAGGLE_UI_NOTEBOOKS/ của ZIP release

1. Chọn trong Kaggle **Settings → Accelerator → GPU T4 ×2** (hai GPU có VRAM riêng).
2. Chọn **File → Import Notebook**, import `V206_KAGGLE_UI_MATD3_T4X2_U4_FP32_VAL100.ipynb` để kiểm tra MATD3; hoặc `V206_KAGGLE_UI_MASAC_T4X2_U4_FP32_VAL100.ipynb` cho MASAC. Chạy 1 notebook ở mỗi thời điểm.
3. Gắn ZIP full source V206 thành Kaggle Dataset rồi chọn Add Input trong notebook. Notebook tự tìm `V206_*FULL_SOURCE*.zip`. Nếu bật Internet, notebook tự clone GitHub V206 branch thay thế. Để `RUN_MODE='preflight'` trước, thấy đúng 2 GPUs và đủ VRAM GPU1.
4. Đổi `RUN_MODE='smoke'` để thử 240 vector steps và nhận diagnostic `tanh` ở step200. Chọn `PARAM_VARIANT='independent'` hoặc `PARAM_VARIANT='shared'`; chạy 2 lượt để so sánh cùng seed 44.
5. Chỉ nếu muốn full pilot 11k/20k, đổi `RUN_MODE='train'`, `ACKNOWLEDGE_COLLAPSE_RISK=True`, cài Kaggle Secrets `WANDB_API_KEY`, `HF_TOKEN` và chuẩn bị GPU quota. Pipeline chạy Val100 best checkpoint, Test1000 final, không phải Val50.

**Không BatchNorm, không thay MATD3/MASAC loss/target, không AMP.** Một seed phù hợp smoke/pilot; run MASAC chưa có Val100/Test1000 mới.
