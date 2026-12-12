# Đồng bộ GitHub trước khi thu hồi máy Clore — 12-12-2026

## Phạm vi

Yêu cầu: đồng bộ code hiện tại lên GitHub, bỏ checkpoint. Nhánh sao lưu: `backup/matd3-masac-v399r1-no-checkpoints-20261212` trên `truongdaoanhduy/uav_network`. Base là remote main `d960e5ba7c834e70b30f549b4bc8d62cbfa4236b` (V265). Không hợp nhất vào main vì đây là bản sao lưu nghiên cứu còn các lỗi toàn repo đã ghi nhận.

Source được lấy từ ZIP đã kiểm hash, không lấy từ thư mục chứa venv. Root repo giữ World V399R1; learner mới ở `baselines/matd3_masac/`. Scientific code được giữ nguyên byte so với release; chỉ thêm hướng dẫn đồng bộ và quy tắc bỏ artifacts.

## Nguồn đã kiểm

| Nguồn | SHA256 |
|---|---|
| V399R1_CPU_VERIFICATION_FULL_CODE_LOGS_20261212.zip | `ca2f81eb466a7c50995e9f5237828a121ab1a3c26cccd864d0853a57de35971a` |
| MATD3_ACTIVATION_OBSNORM_SEED44_20261212.zip | `6b49ccd732be6788552ab5be212a444e89c28dcba20d44c69356ed8717ca64dd` |
| MATD3_MASAC_FULL_CODE_AND_ALL_LOGS_20261212.zip | `8986c7bf606944793461caad19ae817d13e78de6b4ed35e4f53f9827f1529613` |

Hash tập 469 file World mà thử nghiệm mới dùng: `f8cd29a54de50a5d1a3b7d1e396cc06c55a5b17d07a9d5f282e0d06089b893c0`. UavNetSim submodule pin: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

Các ZIP gốc và checkpoint tại Sandbox được giữ nguyên. Nguồn của bản sao lưu không phụ thuộc máy Clore. Lượt này không gọi thao tác destroy máy hoặc chạy huấn luyện.

## Giới hạn nội dung Git

Không thêm model/checkpoint (`.pt/.pth/.ckpt/.safetensors`), replay arrays, archive nhị phân, cache, venv hoặc credential. Giữ source audit cần cho imports và config JSON/YAML. Giữ evidence đã có trên base và tài liệu/metadata lịch sử của release; raw output mới nằm trong ZIP ngoài Git.

Manifest nguồn, danh sách loại trừ, log kiểm thử và biên nhận push đầy đủ được lưu tại:
`/home/aduy/Downloads/UAV_GITHUB_SYNC_RECEIPTS_20261212/`.

Các manifest/source hashes nằm trong tài liệu release cũ mô tả snapshot ZIP tại thời điểm cũ; chúng không tự trở thành manifest đầy đủ của commit Git mới. Manifest đồng bộ riêng đối chiếu từng file được chép, và tập runtime World được kiểm lại.

## Đọc đúng kết quả

26 contract tests của learner đã PASS ở release và đã PASS lại từ vị trí mới trong Git (26 passed in 1.88s). Hash 469 file World khớp release; index không có checkpoint hoặc raw output nhị phân mới. Kết quả kiểm chứng được ghi trong `docs/GITHUB_SYNC_VERIFICATION_20261212.json`.

Toàn repo V399R1 không PASS: 179 failure elements / 174 testcase identities, 3821 passed, 255 skipped trong lần kiểm chứng trước. Không chạy lại full suite hoặc training dài chỉ để sao lưu. Không có xác nhận CUDA World/GPU determinism mới.


Kiểm tra whitespace của diff trả exit 2 do whitespace lịch sử trong các bản source/tài liệu/patch được chép nguyên byte. Không tự định dạng lại source khi sao lưu và không gọi đây là diff sạch. Các đường dẫn bị báo được liệt kê trong verification JSON.
