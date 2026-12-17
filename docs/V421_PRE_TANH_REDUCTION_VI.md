# V421: so sánh reduction của pre-Tanh penalty

Ngày 17/12/2026. Chủ dự án chọn giữ `agent_mean` làm baseline và thử riêng
`team_mean`. Factory mặc định không đổi. Runner riêng dùng MATD3 shared
actor/critic, seed44, hidden norm none, lambda0.001, tau0.01, UTD4.

Với p[b,i] là trung bình bình phương logit trên action còn học và m[b,i]
là mặt nạ UAV sống cùng replay hợp lệ:

- agent_mean: sum(m*p) / max(sum(m),1).
- team_mean: sum(m*p) / max(sum(any(m,axis=agent)),1).

Khi cả 6 UAV sống, team_mean mạnh gấp6 tại cùng logits. Không so tỷ lệ penalty
của hai policy đã học khác nhau như bằng chứng của đẳng thức này.
Checkpoint từ chối resume sai reduction trước khi thay trạng thái.

Runner `scripts/experiments/v421_pre_tanh_reduction_trials.py` chạy hai child
process nối tiếp; bank Val dùng seed1000000044 trở đi và giữ map hash giữa
hai nhánh. Mỗi nhánh ghi config, source digest, initialization hashes,
learner checkpoint và windows. Replay boundary có đủ sức chứa cho mọi
transition đang giữ. Không dùng Test1000 để chọn công thức.

CPU integration đã tái hiện lỗi teardown: IndependentSensorLaunch bọc hook
closed-contact nhưng chưa được tháo trước contact.close(). Runner nay tháo
outer sensor trong finally; giữ nguyên công thức, kernel và thứ tự rollout.
44 kiểm thử loss, gradient, checkpoint, hidden norm và train/Val CPU đã qua.

Lượt CUDA nhỏ: E32, B256, replay65536, horizon64,64 vector steps, Val4:

| Reduction | Updates | Val return | Collision UAV-events/episode | OOB UAV-events/episode | GCS coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| agent_mean | 228 | -16375.51953125 | 323 | 362 | 0 |
| team_mean | 228 | -16355.95703125 | 327.5 | 357.75 | 0 |

Cả hai không overflow và cùng initial actor/observation cùng4 map hash.
Đây chỉ là integration pilot; không chứng minh hội tụ hoặc công thức tốt hơn.
Lượt E32 horizon1000 /1000 vector steps /Val100 được lưu riêng trên Vast.
Không gọi đó là baseline E1024 hay20000 episode. Pool production vẫn4000.

Bản checkout thiếu submodule UavNetSim đã làm full regression đầu tiên đỏ;
đã khôi phục đúng c2703f24eb58cdb557a5f67ded5c7b0368a964ed. Giữ log đỏ và
chạy lại các ca bị ảnh hưởng; không biến lỗi môi trường thành bằng chứng PASS.

D3-05 còn có ca CPU tái hiện poll thừa20us khi route mất ở cuối backoff.
Chủ dự án đã chọn V422 riêng để sửa và so sánh. Không sửa nguồn đang chạyV421.
Chưa đo tác động của ca này đến chất lượng học và không quy nó là nguyên nhân
cho mọi vi phạm an toàn của policy.

## Kết quả tiếp tục ngày 17/12/2026

Hai nhánh E32 hoàn tất 1000 vector steps, 32000 transition và3972 updates.
Val100 cùng100 seed/map, horizon1000, khởi tạo actor và observation trùng hash:

| Reduction | Val return | GCS coverage | Collision UAV-events/episode | OOB UAV-events/episode |
| --- | ---: | ---: | ---: | ---: |
| agent_mean | -256305.546875 | 0.2646666765 | 5019.95996 | 5472.27002 |
| team_mean | -95037.5703125 | 0.2180000097 | 446.79999 | 4244.64990 |

Coverage tương ứng3.97/15 và3.27/15 mục tiêu. Cả hai có episode vi phạm
an toàn và ra biên ở tỷ lệ100%; không overflow. Return ít âm hơn không đồng
nghĩa hoàn thành tìm kiếm tốt hơn: team_mean có coverage thấp hơn. Chỉ một
seed train, E32 riêng; không đủ kết luận hội tụ hay ưu thế tổng quát. Giữ
agent_mean mặc định theo quyết định chủ dự án. Không chạy Test1000 cho study.

Val team_mean ban đầu bị preflight từ chối vì một job CUDA V422 chồng VRAM.
Đã chạy lại Val-only, không train lại, SHA checkpoint trước/sau giữ nguyên;
đối chiếu đúng100 seed/map với baseline. STATUS.json lỗi ban đầu được giữ,
RECOVERY_STATUS.json và PAIRED_RECOVERY_RESULTS.json ghi kết quả phục hồi.

Full CPU lần đầu:5332 testcase,33 fail,410 skip. Sau khôi phục đúng submodule
và PYTHONPATH, chạy lại toàn bộ file ảnh hưởng:118 pass,5 skip; kiểm tra XML
cho thấy cả33 node thất bại cũ nay PASS, không thiếu node. Đây là kết quả
full-run cộng targeted rerun, không gọi là một full-run xanh mới.

Chủ dự án chốt giữ reward V421 và chỉ giữ thử nghiệm debit/refund đã có;
không thêm cách tính reward Zhang khác trong lượt tiếp tục này.

Rà soát tiếp nối phát hiện runner đọc lại YAML bên ngoài giữa các child,
có thể báo paired dù8 và9 bước. Nay ghi RUN_CONFIG.json từ dataclass đã
kiểm tra, hash trước/sau mỗi child; đối chiếu config thực tế và ngân sách
trước khi nhận kết quả. V421 còn từ chối Val overflow ở cả child và parent.
Các kết quả CUDA lịch sử có cùng cấu hình, không overflow; giữ nguyên
nguồn/hash của các lượt đó, không gán chúng cho bản runner vừa sửa.
