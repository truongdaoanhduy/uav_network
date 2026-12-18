# Suy luận đối chứng dùng đúng Actor40×100 của pool

Val100 CUDA ee59dc6, batch100 so với50, horizon1000, cùng actor step3:
MATD3 có21 episode lệch năng lượng, tối đa1J; MASAC có5, tối đa0,125J.
Không thấy khác biệt ở các trường nhiệm vụ/packet/identity được kiểm trong
hai lượt này. Chúng vẫn không đạt ngân sách0,001J; không tự tăng ngưỡng.

Ca seed1000000137 được tái hiện bằng world E1, chỉ đổi padding Actor100/50:
hành động lệch tối đa6,61e-6, vị trí0,126099m, tiêu hao theo pin1,082855J.
Giá trị FP32 episode energy tái hiện đúng hai giá trị của Val100 gốc.
Đây không chỉ là lỗi bộ ghi. Dùng chính BatchedActors40×100 của producer,
cả hai lượt E1 cho cùng hành động, vị trí, pin, từng bước năng lượng.
Ca kiểm soát chưa thay thế Val100 hoặc4000-vs100 trên mọi checkpoint.

Mã canonical_inference_v421.py chỉ dùng cho CUDA independent-seed protocol.
Nó đặt observations thật vào các hàng logic của tensor Actor4000 hàng,
chạy chính BatchedActors và toàn bộ agent.act(..., explore=False) của pool,
rồi lấy lại actions của những env thật. Số env mô phỏng không đổi:
Val pool4000, mỗi checkpoint100 ca; Test1000 env đồng thời.
Producer đã dùng40×100 nên nhánh Actor nhanh hiện tại được giữ nguyên.
Không đổi MLP, XY, bộ giải mã, trọng số, loss, RNG, reward hoặc kernel.

Các file mới nằm ở scripts/eval_pool4000; baselines_clean và narrow-inject
không đổi. Hash baseline dùng cho Actor/Critic/replay/runner được giữ nguyên.
Không viết lại fingerprint checkpoint. Evaluation source digest đổi và cache
kết quả cũ không được trộn với code mới. CPU independent evaluation giữ
native Actor layout, được ghi rõ trong metadata; không hứa bitwise CPU/CUDA.

PreciseEnergyEvalProbeV421 chỉ nâng bộ cộng dồn5 chỉ số energy sang FP64,
đọc nguyên giá trị từng bước FP32. Actor, Critic, Warp, reward, observations
và replay vẫn như trước. Ca kiểm soát đo FP32 sum1091462,625J so với tổng
FP64 của cùng step values1091471,466980J. Precision sum mới sửa sự mất mát
khi cộng, không tuyên bố loại hết sai số đo từng bước hoặc sai số vật lý.
Thiếu/sai shape/dtype/device của energy info làm lượt eval báo lỗi;
không phát0 giả do bộ cộng đã được khởi tạo trước.

CLI compare_eval_fp32_v421.py dùng report version2:
numeric_differences ghi mọi chênh energy, numeric_budget_violations ghi
phần vượt0,001J, mission_differences giữ thay đổi identity/nhiệm vụ và lỗi
dữ liệu. Chỉ khi hai danh sách lỗi đều rỗng mới passed=true.
Metadata pool/world/chunk được kiểm cấu trúc và giữ trong
execution_differences; sai cohort/seed/map vẫn fail.
Core comparator cũ được giữ để đọc bằng chứng lịch sử, không sửa raw JSON.

Các kết quả focused/full-suite/CUDA sau tích hợp phải đọc theo đúng SHA
trong báo cáo bàn giao. Chưa gán ca E1 hoặc các lượt ee59dc6 cho bản mới.


## Phát hiện Test1000 ngày18/12/2026 — chưa coi tương đương kết quả cũ

Test1000 mới đã hoàn tất1000world/1000episode cùng lúc, chọn Actor step0 bằng
Val100 trước Test. Đây là fixture train8bước, không phải policy đã hội tụ.
Mean GCS3,852/15, full15 success0%, return−211268,16.

Đối chiếu với Test1000 tại f297f10: các tensor Actor có cùng SHA256
5423b3ab53402597704040a32be65df94b52d35d569cf060e8be42fdfda1a80b;
1000seed và1000map hash giống nhau. File checkpoint và evaluator digest khác,
được giữ nguyên; không đổi fingerprint để ép hai nguồn thành cùng một nguồn.

Trong7trường kết quả đã kiểm,49episode khác ít nhất một trường:48return,
40safety,31uncertainty,18offered DATA,19received DATA,7GCS true targets,
1GCS false-positive count. Có ca seed2000000185 đổi8→2true targets.
Mean GCS của lượt cũ3,862/15 so với3,852/15 của V2; không được giấu khác biệt
cục bộ lớn bằng chênh lệch trung bình nhỏ. Năm tổng năng lượng còn khác cả
precision cộng dồn nên không dùng riêng chúng để kết luận nguyên nhân vật lý.

Các phép đối chiếu *trong* V2 vẫn PASS: MATD3/MASAC Val100 batch100vs50 và
hai cohort pool với đối chứng độc lập đủ1000tick không có khác biệt được bộ
so sánh phát hiện. Điều này không chứng minh V2 tương đương Test native1000 cũ.
Ca kiểm soát seed2000000185 đã chạy đủ1000tick trên cùng E1, cùng Actor,
seed/map/observation ban đầu giống byte, cùng bộ cộng energy FP64. Chỉ đổi
Actor native1000 và pool40x100 đã tái hiện đúng8vs2targets. Hành động bắt đầu
khác tick1, vị trí tick3, hành động rời rạc tick514 và true-target count tick517.
Đây là bằng chứng nhân quả của một ca, không phải chứng minh từng ca trong
49episode đều cùng cơ chế chi tiết. Đang chờ chủ dự án chọn chuẩn số học
cho đối chiếu kết quả cũ; chưa coi hai giao thức tương đương.

Không trộn hai protocol trên cùng kết luận benchmark. Cờ legacy_v420 dành
cho bank seed cũ; nó không phải công tắc khôi phục Actor native1000 trong khi
vẫn giữ bank independent V421. Nhánh sửa chưa được merge main.


## Cập nhật chẩn đoán và lịch Eval/Test trước khi xóa Vast (18/12/2026)

Đối chiếu toàn schema mở rộng thành55episode khác927trường ngoài năng lượng;
7episode khác số mục tiêu. Con số49 ở phần trên chỉ xét7trường đã chọn.
Đã chạy đối chứng cả55ca, cùng E55/checkpoint/seed/map/observation ban đầu
và bộ cộng energy FP64, đủ1000tick mỗi nhánh. Chỉ thay Actor native1000
với pool40×100 đã tái hiện đúng toàn bộ927khác biệt; mỗi nhánh khớp các
bản ghi ngoài năng lượng tương ứng trong lịch sử với0trường sai khác.
Cả7cặp số mục tiêu cũng tái hiện trong đối chứng E1 riêng. Không suy rộng
kết luận này sang mọi checkpoint, thuật toán hoặc GPU; đây là fixture train ngắn.

Chủ dự án giữ Eval4000env/GPU=40checkpoint×100episode, không tăng lên150.
Test một checkpoint chọn bằng Val trên1000env đồng thời; giữ đường tính
Actor canonical40×100 hiện tại. Phần đệm Actor không tạo thêm episode.
Không chia dở một checkpoint giữa hai wave hoặc chọn lại model bằng Test.

Source probe và các bản tạm đã lưu tại
`scripts/archive/vast_diagnostics_20261218/README.md`, kèm nguồn gốc Git blob.
JSON/NPZ bằng chứng giữ riêng trong Library:
`UAV_TEST1000_ACTOR_LAYOUT_EVIDENCE_20261218.zip` và
`UAV_EVAL100_TEST1000_KIEM_CHUNG_20261218.md`. Checkpoint không thuộc bản sao
source này theo yêu cầu chủ dự án. Nhánh vẫn tách khỏi main.
