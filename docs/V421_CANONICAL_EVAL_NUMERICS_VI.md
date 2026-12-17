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
