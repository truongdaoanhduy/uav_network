# V258 — Kiểm toán cấu trúc toàn bộ main (05/12/2026)

## Phạm vi và bằng chứng

Kiểm tra trực tiếp main V257 tại commit c14ca133a2760ea051aaf7fb8f0b533da23003a2
và đối chiếu AGENTS.md, hợp đồng engineering, Git inventory, README, CI,
setup.sh, đường cài đặt, các YAML V254 và runner MATD3 V255.

| Hạng mục Git-tracked trước sửa | Số lượng |
|:--|--:|
| Tổng file | 1.746 |
| Python | 762 |
| docs/ | 663 |
| scripts/ | 298 |
| tests/ | 289 |
| scripts/gpu/ | 230 |
| JSONL | 256 |
| LOG | 106 |
| PNG | 17 |
| CSV | 7 |
| ZIP | 5 |
| SVG | 1 |
| Tổng raw artifacts theo 6 đuôi trên | **392** |

Bộ kiểm tra source trước đó trả 0 violations vì có thể kiểm Python syntax,
giới hạn 500 dòng, bảo vệ credential và một số đường dẫn. Điều này KHÔNG
chứng minh repository sạch file dữ liệu: tập tin .jsonl, .log và .png
cũ chưa được nó đánh dấu là lỗi. Đây là khác biệt giữa source policy
và repository hygiene; không phải lỗi vật lý của kịch bản UAV.

## Đã dọn trong nhánh V258

- Root chỉ giữ README hiện hành, hướng dẫn setup, requirements, meta/manifest.
  Chuyển 3 README phát hành V119/V121/V128 vào docs/archive/ mà vẫn giữ Git history.
- Dời checksum V73 (SOURCE_EMBEDDED_SHA256.txt) vào docs/archive/.
  Nó là checksum của embedded_v73_source.zip, file ZIP này không thuộc
  tree main hiện tại; **không** dùng checksum cũ để xác minh V258.
- Đưa hướng dẫn requirements vào docs/INSTALL.md, cập nhật README và
  docs/INDEX.md.
- Sửa setup.sh để --install dùng requirements-sandbox.txt và --gpu dùng
  requirements-vast.txt (cùng các pin đã chạy thử). Kiểm Python 3.10 cho Vast,
  Python 3.10–3.12 cho CPU trước khi tạo virtualenv. Giữ --dry-run và các
  flag legacy để không làm đứt các lệnh tái lập nghiên cứu.
- --check-only của setup.sh giờ kiểm import MATD3 Actor-BN và YAML V254
  hiện hành, không giả vờ kiểm cả GPU.
- Thêm công cụ check_repo_hygiene.py có chế độ --audit (kiểm kê nợ cũ,
  không xóa) và --enforce-new --base SHA (fail khi commit thêm file
  log, JSONL, plot, ZIP, checkpoint hoặc file lạ ở repo root). Kết nối
  vào GitHub Actions sau source-policy và bảo vệ thêm trường hợp push
  lần đầu một nhánh.
- Thêm tests/__init__.py để Python chọn package tests/ của chính repo,
  không bị package tests từ site-packages chiếm tên. Trước sửa, full-suite
  collect gặp 1 lỗi import tests.test_v200_flex_baseline_and_eval;
  sau sửa, **1.924 tests được collect, 0 collection error** trên Sandbox.
  Đây là collection, chưa phải full-suite execution PASS.
- Thêm bài test behavioral và cập nhật AGENTS.md, hợp đồng engineering
  để khớp trạng thái main hiện tại.

## Phần chưa xóa / chưa chuyển

**392 file bằng chứng lịch sử vẫn nằm trong Git**, có thể cần cho
report, kiểm toán hoặc tái lập thí nghiệm cũ. Nhiều file đã được tham chiếu
bằng đường dẫn tương đối; xóa ngay sẽ làm link hỏng. Muốn xóa an toàn:
lập SHA256 manifest cho từng file, lưu archive ngoài Git với readback,
phân tích tất cả nơi import/đọc, sửa link, chạy tests rồi xóa khỏi HEAD
trên nhánh riêng. Xóa HEAD không làm lịch sử Git trước đó nhỏ đi;
cấm force push viết lại lịch sử.

Không di chuyển hàng trăm script GPU/CSV/tracker có import và nguồn
cũ nếu chưa chứng minh đường gọi không bị phá. Scripts và scenario lịch sử
vẫn được lưu để tái lập, **không** phải mặc định chạy MATD3 hiện tại.

Không sửa các công thức DS/PHY/MAC/AoI, safety shield, battery, MATD3,
MASAC, obs, reward, 40 target, 20 công trình, 7 blackout, hoặc các
YAML V254. Không coi bài test source policy là kết quả đào tạo hội tụ.

## Kiểm chứng

    python scripts/maintenance/check_repo_hygiene.py --audit
    python scripts/maintenance/check_repo_hygiene.py --enforce-new --base BASE_SHA
    python scripts/maintenance/check_project_policy.py --scope full
    python scripts/maintenance/verify_source_manifests.py --check
    PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests/test_v258_repo_hygiene.py

Đối chiếu 185 tệp Markdown và các liên kết tương đối tìm thấy
**27 liên kết chưa resolve trong môi trường hiện tại**; 26 nằm ở docs/
(đa số trong một README được archive từ V179) và 1 trong research/.
Các link dẫn tới outputs/ đã ignored/mất trên checkout hiện tại
không được tự chế dữ liệu để làm xanh. Đường dẫn trong README chính
và docs/INDEX.md hiện kiểm tra 0 broken links.

Phân biệt rõ: NEW_HYGIENE PASS = không tạo thêm nợ mới. Nó KHÔNG có
nghĩa nợ lịch sử đã bằng 0, và không chứng minh toàn bộ 1.746 file
được test bằng GPU. Các test lịch sử không thuộc active CI có thể vẫn lỗi runtime hoặc
không còn hợp với source freeze; collection PASS chưa thay cho run PASS.
