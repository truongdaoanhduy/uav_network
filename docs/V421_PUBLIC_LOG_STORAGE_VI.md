# Lưu log trên Hugging Face public

Chủ dự án chọn ngày17/12/2026 để dùng kho public hiện có, không thuê thêm
compute HF. Dataset đã xác nhận public là
`duy95/uav-search-diagnostics`. Mã GitHub riêng tư và thông tin đăng nhập không
được đưa vào log payload. Mọi dữ liệu upload public đều có thể được người khác đọc.

Train preset:

```bash
python scripts/v421_train_only_utd4.py --algo matd3 --outer-steps 1000 \
  --device cuda:0 --checkpoint-dir /path/new-run --compress-logs \
  --hf-log-repo duy95/uav-search-diagnostics --hf-log-visibility public
```

Tham số `--hf-log-visibility public` được truyền qua preset, runner và training
hook. Deferred Eval/Test nhận cùng lựa chọn. Mặc định API vẫn là private để
không biến một lệnh cũ thành công bố dữ liệu. Visibility được ghi trong state;
resume không được tự đổi visibility. Repo có visibility khác yêu cầu bị từ
chối trước commit; code không chuyển một repo private sẵn có sang public.

Upload SDK nền vẫn cần thông tin xác thực ghi HF trên máy chạy; public không
có nghĩa người bất kỳ được ghi. Tải/restore dataset public có thể chạy không
token. Plugin HF có phiên xác thực riêng; không suy ra runtime đã có token
chỉ vì plugin đăng nhập. Không trích token từ plugin.

Phép kiểm tra ba bản ghi giả lập đã thực hiện với upload bằng phiên browser
của chủ dự án, vì phiên OAuth plugin bị từ chối ghi. Commit public:
https://huggingface.co/datasets/duy95/uav-search-diagnostics/commit/54332105b20fec6e7933d2e16bacc4fa1fa6188f

SDK `huggingface_hub` đã tải đúng commit không dùng token: bốn payload khớp
byte, ba bản ghi khôi phục nguyên kiểu và nội dung. Archiver nhận receipt của
commit đã được kiểm byte, restart không yêu cầu commit thêm. Đây không phải
kiểm chứng SDK upload nền trên Vast đã được xác thực. Không thuê compute HF,
không đưa token, code, model hoặc log thí nghiệm thật vào fixture public.
Bằng chứng đầy đủ ở ngoài Git, trong hồ sơ kiểm thử của lượt làm việc.
