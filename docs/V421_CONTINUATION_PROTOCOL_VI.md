# V421: tiếp tục xác minh lỗi và giao thức Eval/Test

Ngày 17/12/2026. Nhánh làm việc: `fix/v421-verified-rootcause-20261217`.
Gốc kiểm toán: `df5582e`; bản tiếp nhận đầu lượt này: `fe2f396`.
Không xem 72 nhãn VERIFIED trong ZIP là 72 lỗi đã được tự xác minh hoặc sửa.

## Giao thức đánh giá đã làm rõ với chủ dự án

Train giữ một training seed 44. Điều đó không yêu cầu Eval/Test lặp lại một
bản đồ. Cần phân biệt training seed, seed gốc của một bộ sinh, và episode seed.
Code V420 dùng khóa gồm seed, world index và episode: một seed gốc có thể sinh
nhiều bản đồ khác nhau. Phép đo CPU thực tế đã thấy 100/100 hash trạng thái ban
đầu khác nhau với seed gốc 1000000044. Lỗi V420 là cách chia batch ảnh hưởng
đến danh tính bank Test1000, không phải mọi world cùng seed đều giống nhau.

V421 mặc định dùng `V421_INDEPENDENT_EPISODE_SEEDS_1`:

| Pha | Policy | Episode seeds | Thực thi |
| --- | --- | --- | --- |
| Train | MATD3 hoặc MASAC | Training seed 44 | Giữ cấu hình train hiện tại |
| Val100 | Từng checkpoint | 1000000044 đến 1000000143 | Cùng bank cho mọi checkpoint |
| Test1000 | Checkpoint đã chọn bằng Val | 2000000044 đến 2000001043 | 1.000 env đồng thời |

Cập nhật theo yêu cầu ngày 17/12/2026: pool Val giảm từ 8.100 xuống đúng
4.000 world/GPU, tối đa 40 checkpoint mỗi GPU mỗi wave. Checkpoint 1 dùng env
1–100, checkpoint 2 dùng env 101–200, đến checkpoint 40 dùng env 3901–4000.
GPU tiếp theo nhận checkpoint 41 trở đi; hết GPU thì mở wave kế tiếp. Nhóm
cuối vẫn cấp phát đủ 4.000, khóa world đệm và loại chúng khỏi thống kê.
Test vẫn là best checkpoint chạy 1.000 env với 1.000 seed riêng đồng thời.
Tên backend chính là `pool4000`; `pool8100` chỉ còn là alias CLI tương thích,
không phải lời hứa cấp phát 8.100. Mọi plan/result ghi kích thước thực tế.
Preflight yêu cầu đủ VRAM trống; không tự giảm pool hoặc queue Q=200.
100 seed khác nhau **trong một checkpoint**; cùng 100 seed được dùng lại
**giữa các checkpoint** để so sánh trên cùng ca. Test là bank 1.000 seed tách
khỏi Val và training seed. Không chọn checkpoint hoặc chọn norm bằng Test.
Số 100 và 1.000 là ngân sách thí nghiệm của dự án, không phải chuẩn bắt buộc
cho mọi bài RL. Episode seeds không tương đương nhiều lần huấn luyện độc lập.

Mỗi ca mới được tạo bằng reset E=1 nguyên gốc rồi đưa toàn bộ trạng thái vật
lý/mạng vào pool. Sensing V421 tách slot vật lý khỏi chỉ số RNG logic 0. Khi
rollout, toàn pool vẫn chạy kernel song song; không chạy 8.100 vòng Python mỗi
tick. Seed và hash buildings/blackouts/truth được ghi theo từng episode.
Hash bản đồ không lấy vị trí UAV làm bằng chứng bản đồ địa hình khác nhau.

Khởi tạo bank hiện còn vòng lặp theo seed, thực hiện một lần trước rollout.
Đây là chi phí khởi tạo cần đo, không được mô tả là khởi tạo hoàn toàn song song.
Các kiểm thử CPU đã so sánh observation, reward, done và RNG MAC/sensor của
cùng seed khi chạy riêng, ở các slot checkpoint khác nhau và với batch khác nhau.
Kiểm tra CUDA/4000-world thực tế phải được báo riêng; kiểm thử CPU không thay thế nó.

Kết quả cũ được giữ bằng `--seed-protocol legacy_v420`. Không dùng lẫn chúng
với bank V421. Cache Val/Test mới yêu cầu evaluator digest đúng và seed/map
identity đúng. Khôi phục qua backend khác giữ nguyên bank; thay nguồn đánh giá
hoặc đổi bank sẽ bị từ chối. Không ghi đè nhãn cũ để làm kết quả mới hợp lệ.

## Những sửa tiếp nối đã có ca tái hiện

- AoI chẩn đoán Val/Test bỏ world-step không còn UAV sống. Episode không có
  mẫu AoI hợp lệ giữ `None`; trung bình không đưa giá trị 0 giả vào mẫu số.
- Evaluator digest bao gồm implementation metric và baseline modules; journal
  chỉ còn `.shards` vẫn được đọc; cache thiếu hoặc sai provenance bị từ chối.
- Factory V421 bảo vệ lỗi sau auto-reset và cache Torch/Warp stream. Lỗi reset
  đi vào `reset_failed` và cờ lỗi trước replay. Kernel/adapter V420 đóng băng
  vẫn nguyên để tái lập lịch sử; không nói API V420 trực tiếp đã được viết lại.
- Bổ sung các counter sẵn có: requested/admitted/offered/received DATA, peer,
  end-to-end ACK, retransmit, ACK PHY ok/fail, control, delivered bits/delay.
  Chưa có phân phối SINR theo từng sự kiện; không lấy last-SINR làm trung bình sự kiện.
- Checkpoint lưu sums/weights/counter baseline của chẩn đoán và reward/log window
  đang dở. Preflight kiểm tra trước khi khôi phục. Throughput thời gian thực
  không được yêu cầu bằng bit giữa các lượt chạy.
- Archiver xả log nhỏ theo thời gian; mặc định upload 180s. Force flush được
  thử lại dù đang backoff. Cùng thư mục/run khởi động lại giữ namespace và offsets.
  Một fork thí nghiệm thật sự vẫn có namespace riêng, không nhập hai lịch sử khác nhau.
- HF chỉ nhận Zstd lossless + index + manifest checksum, không gửi thêm bản Parquet
  trùng nội dung. Parquet cục bộ có raw JSON để giữ list/nested records.
- Nén chạy ngoài lock; trước publish phải kiểm tra lại pending entry. Rollback
  trong lúc nén không làm hỏng lịch sử mới. Unlink rotation intent có fsync thư mục.
- Restore từ HF ghim một commit, kiểm SHA256 file và raw shard, chỉ công bố thư mục
  sau khi xác minh. Kiểm thử local không được gọi là đã khôi phục online thành công.
- W&B có chung trục `env_step = vector_step * train_envs` cho các pha. KPI
  episode return/targets/PDR giữ đúng đơn vị. Các component per-step chưa được
  đổi giả thành per-episode; không overlay hai đơn vị khác nhau.

## Các thử nghiệm được chủ dự án chốt trước đó

Giữ componentwise Tanh cho XY như hai đầu Fx/Fy trong Fig.3 Zhang 2024,
trang PDF 8 (tạp chí 3834). Paper dùng hidden 128/128 và Noise Net cho DCDDPG;
không gọi MATD3 256/256 của dự án là bản sao đầy đủ kiến trúc paper đó.
Giữ adapter/giới hạn vật lý V420 theo quyết định trước. Không suy ra L2 force
projection trong adapter có mặt trong Fig.3. Norm không xóa được zero radial
Jacobian của phép chiếu cứng nếu vẫn giữ phép chiếu đó.

Thử riêng `Linear -> Norm -> ReLU` với none, BatchNorm, LayerNorm, RMSNorm.
Default baseline không tự đổi norm. Reward live-confirmation debit/refund và
obs/reward normalization là tùy chọn V421, default tắt. Ba RF head vẫn học,
max 0.1W; actor 91D, eta=0, PHY cố định vị trí trong tick 1s.

Lượt chẩn đoán Vast dùng E32, replay65536, batch256, 1000 vector steps/norm,
không phải baseline E1024/replay1M. Các Val100 của lượt đã khởi chạy dùng bank
V420 cũ, phải ghi nhãn đúng; không trộn với giao thức seed V421 vừa bổ sung.

## Giới hạn đang kiểm tra

- Pool 8100 không phù hợp RTX3060 12GiB với Q=200. Chủ dự án đã đổi
  ngân sách thành 4000; kiểm tra CUDA thực tế phải được báo riêng với đúng kích thước. Chưa tối ưu cấp phát DSDV bằng dummy/shared buffer vì cần
  chứng minh không có truy cập và không tạo rò rỉ giữa world.
- CPU Celeron G3900 trên Vast không có AVX/F16C. Warp 1.20.1 ép `+f16c`
  sau user flags trong `native/clang/clang.cpp`, làm kernel FP32/int sinh AVX
  (`vzeroupper`) dù thử generic flags, explicit no-AVX và tắt PCH.
  Đã build CPU riêng từ tag v1.20.1, commit
  `74026ae841bef9dd2d33328078cd34da60c8ec2a`, bỏ ép F16C và thêm hai runtime
  symbol `__extendhfsf2`/`__truncsfhf2` cho chuyển half bằng phần mềm.
  Kernel từng crash, 10.009 chuyển float→half và 65.536 mẫu bit half→float
  đã qua trên CPU Vast. Build script tái lập đã chạy thành công và tạo wheel
  local `1.20.1+v421.noavx`; đây là bản CPU riêng, không thay wheel CUDA.
  Wheel build Ubuntu24.04 dùng GLIBC2.38 nên gắn `linux_x86_64`, không tuyên bố
  tương thích manylinux2.28. Máy/distribution khác nên build tại chỗ.
- Phép đo riêng trên CPU Vast cho thấy 100/100 hash bản đồ cũ và 1000/1000
  hash bản đồ mới khác nhau, chỉ lấy buildings/blackouts/truth, bỏ vị trí UAV.
  Đây là phép đo bản đồ khởi tạo; không phải Test1000 rollout/CUDA concurrent.
- Chưa xác minh độc lập hết 104 finding. Không sửa lựa chọn khoa học/legacy
  chỉ để biến cả ma trận thành PASS. Không suy ra hết bug từ pytest xanh.

## Hai đính chính và lỗi bổ sung từ kiểm tra tiếp nối

Checkpoint giữa cửa sổ Fig10 có thể giữ terminal event chưa flush; một lần
flush sau checkpoint lại ghi event đó với `event_step <= checkpoint_step`.
Trước đây resume giữ cả bản journal lẫn staged tensor, dẫn tới đếm trùng rồi
`Fig10 raw episode count differs from checkpoint`. Nay journal chỉ giữ đến
`stage_start - 1`, phần đang dở lấy đúng một lần từ checkpoint. Bài kiểm tra
full-session giữa cửa sổ cùng 10 kiểm thử Fig10 liên quan đã qua trên Sandbox.

D5-06 trong ZIP cần phân biệt ST bias với temperature mismatch. Với hàm hard
one-hot hiện tại, `argmax((logits + gumbel) / tau)` không đổi khi `tau > 0`:
phép thử cùng nhiễu ở tau0.2/1/5 cho cùng chỉ số nhưng gradient norm khác nhau.
Vì vậy entropy categorical không cần chia tau chỉ vì surrogate gradient dùng
tau khác 1. ST gradient vẫn có bias theo thiết kế; đổi sang exact enumeration
là thay đổi thuật toán cần thí nghiệm riêng, không phải bản vá entropy tự động.

Test chỉ đánh giá best checkpoint đã chọn bằng Val nên một điểm aggregate
Test trên trục checkpoint là hợp lý. Có thể xem phân phối 1000 episode từ
raw records; không vẽ thêm một đường Test qua mọi checkpoint để chọn best.

Full regression bản GateC ghi nhận một test cũ vẫn đòi Python3.10 trong
`setup.sh`, dù Warp1.20.1 yêu cầu >=3.11. Đã sửa kỳ vọng test về runtime3.11–3.12,
không hạ điều kiện cài đặt. Các test đối chiếu UavNetSim trong bản sao bỏ `.git`
cũng fail truy vấn upstream HEAD; phải chạy lại với nguồn upstream đã ghim SHA
hoặc giữ metadata submodule. Không cộng các lần chạy lỗi này vào số PASS.

Build CPU riêng (chọn thư mục output mới; chạy sau khi có project requirements):

```bash
python scripts/maintenance/warp_noavx/build.py \
  --python /duong/dan/project-venv/bin/python \
  --output /duong/dan/warp-cpu-noavx
```

Dùng `/duong/dan/warp-cpu-noavx/venv/bin/python ... --device cpu` cho CPU.
Kernel cache được tách riêng. Python/venv CUDA hiện có vẫn dùng cho CUDA.

## Nguồn đối chiếu phương pháp

- Gymnasium: reset cho phép một seed gốc hoặc danh sách seed theo env:
  https://gymnasium.farama.org/main/api/vector/sync_vector_env/
- Stable-Baselines3: chia episode tĩnh cho vector env để đánh giá song song:
  https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html
- BenchMARL: `_setup_task` và `_evaluation_loop` có vectorized/static evaluation:
  https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/experiment/experiment.py
- CoinRun: tách tập train/test thủ tục để đo generalization:
  https://proceedings.mlr.press/v97/cobbe19a.html
- RLiable: phân biệt biến thiên qua các training run với điểm ước lượng hữu hạn:
  https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html
- Warp release và CPU compiler flags:
  https://github.com/NVIDIA/warp/releases/tag/v1.20.1
  https://nvidia.github.io/warp/v1.20/api_reference/_generated/warp.config.cpu_compiler_flags.html


## Bộ đếm optimizer sau 2^24 cập nhật

D5-16 có lỗi số học thật: clock FP32 dừng tăng ở 16.777.216. Clock của
`ZeroDriftMaskedAdamFP32` nay dùng int64, còn trọng số, moment và bias correction
vẫn FP32. Clock int64 được giữ nguyên qua checkpoint; clock FP32 cũ chỉ được
nạp nếu nguyên, không âm, hữu hạn và nhỏ hơn 2^24. Từ ngưỡng đó không thể biết
đã mất bao nhiêu bước, nên từ chối thay vì đoán. Preflight dùng cùng bộ kiểm tra
trước khi thay trạng thái. Các norm trial đang chạy giữ nguồn đóng băng ban đầu;
không đổi optimizer giữa bốn lượt. Phép thử số học và exact resume CPU đã qua.
Chưa biến optimizer này thành fused kernel hoặc tự thêm weight decay.


## Đóng evaluator bất đồng bộ

D6-03: sentinel có timeout và tiếp tục rút kết quả trong khi chờ. Worker kẹt
bị terminate rồi kill nếu cần, đều có thời hạn; queue feeder không được giữ
interpreter sau khi hủy peer. Log ghi rõ graceful/failed/terminated/killed,
không gọi phần evaluation bị hủy là đã hoàn tất. Cleanup evaluator vẫn chạy
khi hook close lỗi. Kiểm thử dùng child process thật, queue đầy và child bỏ qua
SIGTERM. Actor tốt nhất async lưu `*_best_async_actor.pt`, không còn ghi đè
`*_best_policy.pt` dạng learner/optimizer của inline eval. Rolling checkpoint
đã lấy best score từ kết quả async thực nhận; metric chưa về chưa thể được coi
là đã đánh giá. Test1000/deferred production không đi qua nhánh opt-in này.
