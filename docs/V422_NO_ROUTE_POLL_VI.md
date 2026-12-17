# V422: bỏ CCA poll khi hết route

Chủ dự án chọn thử nghiệm riêng; V420/V421 và reward hiện tại giữ nguyên.
V422 chỉ gắn tường minh vào world có V421 closed contact, Neighbor82.

D3-05 tái hiện qua network.step(): DATA còn trong queue nhưng route vừa hết
hạn ở lúc kết thúc backoff, kênh idle; V421 giữ frozen/owner và hẹn poll
20 microsecond như kênh bận. V422 xóa frozen và backoff owner/countdown,
giữ packet trong queue; không tạo busy-channel poll. Route/HELLO hợp lệ và
kênh thực sự bận giữ logic cũ. Không thay PHY, RF power, TTL, reward hay XY.

Mã V422 tách riêng kernel và dispatch. Không patch module toàn process.
World checkpoint chứa marker và contract hash V422; checkpoint V421/V422
bị từ chối nạp chéo. Close từ chối tháo hook sai thứ tự và idempotent.
Khóa configs/experiments/v422_no_route_lock.json ghim toàn bộ nguồn thực thi
và SHA cha V421; verify_scenario_lock_v422.py kiểm tra cả ancestry V420.

CPU và CUDA có4 ca trạng thái: kênh idle + không route thay đúng3 mảng
source_listen_poll_due, backoff_rem, frozen; các ca busy/no-route,
busy/route, idle/route giữ mọi mảng mạng giống nhau từng phần tử.

Runner scripts/experiments/v422_no_route_trials.py nhận checkpoint của study
V421 closed-contact pre-Tanh. Đóng băng bytes checkpoint trước khi chạy,
chạy hai variant nối tiếp trong child process, cùng seed/map Val độc lập.
CLI/YAML/dataclass kiểm tra cấu hình; kết quả ghi contract và checkpoint SHA.

CUDA pilot:2 actor checkpoint từ study64 bước, mỗi actor chạy4 episode
horizon64 cho từng variant. Cả4 ca hoàn tất không overflow, cùng policy và
map hashes. Return hai variant bằng nhau cho mỗi actor (-16375.51953125,
-16355.95703125); GCS coverage đều0. Thời gian V421/V422 lần lượt khoảng
13.19/13.24s và13.79/13.83s. Đây không phải benchmark tốc độ có ý nghĩa,
không chứng minh V422 tăng chất lượng policy. Chưa train V422 hay Test1000.
Đã chạy tiếp Val100 horizon1000 trên cùng actor team_mean train1000 bước:
V421/V422 có cùng mọi episode record và aggregate nghiệp vụ:3.27/15 mục tiêu,
return khoảng-95037.57, collision-risk100% episode, OOB100%, overflow0.
Thời gian769.58/767.74s chỉ một lượt; không kết luận tốc độ tăng từ chênh này. Ca unit chủ đích chứng minh lỗi
poll đã sửa; pilot chỉ kiểm tích hợp trên CUDA, không chứng minh tác động học.

Dùng riêng: python scripts/experiments/v422_no_route_trials.py --checkpoint
/path/to/closed_contact_study/learner.pt --output /path/to/new_empty_output
--device cuda:0. Mặc định100 episode,1000 tick, chạy serial. Giữ checkpoint
và log ngoài Git. Cấu hình eval chính V421 vẫn4000 env/GPU; study V422 này
không đổi backend production và không chọn policy bằng held-out Test1000.

Rà soát tiếp nối phát hiện runner đọc lại YAML bên ngoài giữa các child,
có thể báo paired dù8 và9 bước. Nay ghi RUN_CONFIG.json từ dataclass đã
kiểm tra, hash trước/sau mỗi child; đối chiếu config thực tế và ngân sách
trước khi nhận kết quả. V421 còn từ chối Val overflow ở cả child và parent.
Các kết quả CUDA lịch sử có cùng cấu hình, không overflow; giữ nguyên
nguồn/hash của các lượt đó, không gán chúng cho bản runner vừa sửa.

Bản guard runner mới được đối chiếu285 file runtime với nguồn Sandbox trước
kiểm CUDA nhỏ riêng; không sửa nguồn của lượt Val100 đã đóng băng. Full
regression và các kiểm tra tiếp nối được ghi ở báo cáo giao kèm, giữ giới hạn
phạm vi/phiên bản của từng lượt thay vì gán toàn bộ kết quả cũ cho source mới.

CUDA kiểm tra runner sau sửa:2reduction, E2/B4/R32,8steps/16updates mỗi nhánh,
Val2×4tick; tiếp đó2variant mạng trên cùng checkpoint,2episode×4tick.
Cả hai stage exit0, paired=true, mọi Val overflow0. Đây là smoke của guard
mới, không thay thế Val100 hoặc benchmark4000 đã ghi phiên bản riêng.
