# V420: Val100 theo pool 8.100 env/GPU và Test1000

Mã mới ở `scripts/eval_pool8100/`, nối vào
`scripts/v419_deferred_val100_test1000.py`. Nhánh phát triển:
`feat/v420-eval-pool8100-20261217`, bắt đầu từ `d644ef5`.

## Cách chia checkpoint

| GPU | Env cục bộ | Checkpoint ở lượt đầu |
|---|---|---|
| cuda:0 | 1–100 | 1 |
| cuda:0 | 101–200 | 2 |
| cuda:0 | 8.001–8.100 | 81 |
| cuda:1 | 1–100 | 82 |
| cuda:1 | 8.001–8.100 | 162 |

Mỗi GPU được dùng cấp phát đúng 8.100 env; mỗi checkpoint có đúng 100 episode.
Các GPU trong cùng lượt khởi động đồng thời. Nếu còn checkpoint sau khi hết
GPU, tạo lượt tiếp theo. Checkpoint còn thiếu trong lượt cuối là padding;
env padding được đóng băng và không góp vào metric. Nếu chỉ còn ít hơn 82
checkpoint thì một GPU đã chứa đủ công việc; không tạo thêm công việc giả.

Actor150 và Top20 được giữ trong hai journal riêng. Chỉ Actor150 vào biểu đồ
hội tụ. Cả hai nhóm tham gia chọn best theo đúng thứ tự metric đã có.
Chỉ best chạy Test1000, với 1.000 env trong một batch trên một GPU.

## Chạy trên GPU đủ VRAM

```bash
python scripts/v419_deferred_val100_test1000.py \
  --bank-dir /path/to/run/actor_bank \
  --output-dir /path/to/new_eval_output \
  --device cuda:0 --eval-backend pool8100 --gpu-devices auto
```

`--gpu-devices 0,1` chọn hai GPU cụ thể; `--gpu-devices 0` chọn một GPU.
`--dry-run` chỉ in kế hoạch. CUDA mặc định `auto` chọn pool8100; CPU tiếp tục
chạy tuần tự. `--eval-backend sequential` giữ cách chạy trước đó.
Các tùy chọn W&B và log nén/HF của entrypoint vẫn dùng được.

Không tự thuê GPU mới, không push GitHub và không chạy full Val100/Test1000
trong lượt triển khai này. Người dùng đã chọn chỉ kiểm thử, giữ pool 8.100
cho GPU lớn hơn.

## Tính đúng đắn và resume

Mỗi cohort sao chép đầy đủ trạng thái đầu của cùng bộ 100 world chuẩn,
bao gồm bản đồ, ledger, RNG MAC và các prior của adapter. Riêng cảm biến
chạy bằng view từng cohort để hàm random hiện hành vẫn dùng world index
0–99. Chỉ copy bản đồ mà không xử lý index này sẽ làm mất paired randomness.
Network và physics vẫn chạy thành batch toàn pool.

Actor forward dùng vmap trên chính module chuẩn; action mask, RF power và
phép tạo XY giữ nguyên. Không sửa learner, reward hay source mô phỏng.
Baseline source digest tiếp tục là
`80e49e144e5cd6b2b33b3a8c7c8929e13e4e139ac96cc956823e35fc6440b6f0`.
Kết quả pool còn lưu digest riêng của mã evaluator; đổi mã này sẽ không tái
sử dụng cache/journal pool cũ. Kết quả tuần tự trước đó vẫn resume được.

Test1000 một batch có seed-bank identity khác test cũ chia batch 100. Không
đổi nhãn hay âm thầm tái sử dụng kết quả từ protocol cũ; dùng output mới.

## Phép đo thực tế trên RTX 3060 12 GB

Benchmark dùng hai actor thật, mỗi actor 100 episode, horizon rút ngắn 16
bước để kiểm thử; đây không phải kết quả Val100/Test1000 của nhiệm vụ đầy đủ.

| Cách chạy | Thời gian rollout + probe |
|---|---:|
| Hai checkpoint tuần tự, mỗi lần 100 env | 61,405 giây |
| Hai checkpoint cùng pool 200 env | 40,714 giây |
| Tăng tốc trong phép đo này | 1,508 lần |

Cả sáu metric so sánh (return, GCS TP, uncertainty, safety, matured PDR,
E2E delay) khớp hoàn toàn ở cả hai checkpoint. Phép đo đầu cũng cho khoảng
1,52 lần. Chưa đo được tốc độ 8.100 env và chưa có máy nhiều GPU để đo scaling.
Không thể hứa tăng tốc 81 lần hay tăng tuyến tính theo số GPU.

Cấp phát mới 1.000 env thành công trong 2,55 giây, còn khoảng 6,31 GiB VRAM
trống ở thời điểm đo. Đây chỉ là capacity check, chưa chạy held-out rollout.
Không chạy capacity check ngay sau nhiều world còn giữ allocator cache;
đo bằng tiến trình mới để tách trạng thái bộ nhớ của benchmark.

Cấp phát 8.100 env bị bộ preflight chuẩn từ chối: riêng network SoA cần
12.527.468.100 byte (~11,67 GiB), vượt ngưỡng an toàn của GPU hiện tại, chưa
tính world buffers, actor và workspace. Code báo lỗi rõ và không giảm env.
Chưa xác nhận dung lượng VRAM đủ cho toàn bộ pool; cần đo trên GPU lớn hơn.

## Tài liệu kỹ thuật đã đối chiếu

- [NVIDIA Warp 1.18 FAQ: nhiều GPU](https://nvidia.github.io/warp/v1.18/user_guide/faq.html).
- [PyTorch: model ensembling/vmap](https://docs.pytorch.org/tutorials/intermediate/ensembling.html).
- [PyTorch: multiprocessing](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html).

Exa, Octen, Parallel, Firecrawl và Context7 đã được dùng để tìm/đối chiếu
tài liệu chính thức. GitHub connector trả 404 cho repository của người dùng;
Liner không thực hiện truy vấn vì tài khoản yêu cầu phương thức thanh toán.
Không có thao tác thanh toán hay cài thêm skill.

## Kiểm thử bản cuối

- CPU toàn repository: 47/47 nhóm, 4.698 PASS, 391 SKIP, 0 failure/error.
- CUDA regression được hỗ trợ: 1.181 PASS, 2 SKIP, 0 failure/error.
- Bộ pool bản cuối: CPU 25 PASS / 1 SKIP; CUDA 26 PASS.
- Kiểm tra resume CUDA thật MATD3/MASAC PASS.
- Source manifests, scenario lock, source/Git policy và kiểm tra diff PASS.
- Review độc lập: ba lỗi điều phối đã sửa và có test RED/GREEN; đã bổ sung
  cache compiler riêng từng worker và kiểm tra padding bị đóng băng.
