# Rà soát độc lập trước thực nghiệm — MATD3 / MASAC

Ngày: **2026-12-12**. Reviewer: `baseline_reference_review`, tách khỏi tác tử triển khai và chạy thực nghiệm.

## Phạm vi và kết luận

Đây là **rà soát tĩnh có giới hạn**, đọc code và nguồn đã pin. Reviewer không sửa learner, không chạy test, không huấn luyện và không chạy World trong lượt rà soát này. Đã đọc bản sửa `run_world.evaluate`, các module learner liên quan và đối chiếu `SOURCE_MAP.md`, `THIRD_PARTY_NOTICES.md`, provenance và LICENSE đang lưu.

Bản sửa evaluation xử lý đúng lỗi cộng lặp reward của environment đã kết thúc theo đường đi code được kiểm. Hai tài liệu mô tả đúng các lựa chọn khoa học quan trọng dưới đây. Không thấy thêm lỗi chặn trong phạm vi đọc này; điều đó không chứng minh toàn package, toàn World hoặc repository lịch sử hết lỗi. Kết quả thực thi phải dựa vào log riêng của tác tử chạy CPU.

**Điều kiện đóng gói còn phải giữ:** các bản nguyên source/README MATD3 không có LICENSE hiện nằm trong workspace tham chiếu phải được loại khỏi ZIP giao. Reviewer chưa kiểm tra manifest của ZIP cuối cùng.

## 1. Lỗi evaluation đã được sửa trong code

World giữ lại reward cuối khi một slot đã `done`: `_reward_v79` trong source World trả về ngay ở nhánh `done[e] != 0`, không đặt reward về 0. Evaluation cũ cộng reward của tất cả slots cho đến khi tất cả kết thúc, vì vậy có thể tính terminal reward nhiều lần.

Bản hiện tại trong `src/uav_baselines/run_world.py`:

- Dùng `active` theo environment; cộng reward và tăng episode length chỉ cho slots còn active **trước** bước hiện tại.
- Cập nhật `active` sau khi đã ghi nhận terminal transition, nên reward của bước kết thúc vẫn được tính đúng một lần.
- Chỉ cập nhật `final_info` cho slots còn active; coverage, AoI và counter GCS của slot đã kết thúc được giữ tại lần kết thúc đầu tiên.
- Chỉ lấy observation của slots active vào diagnostics; thống kê XY còn lọc agent sống.
- Dừng khi không còn slot active; giữ giới hạn finite horizon.

Đã đọc `tests/test_collector_contracts.py`: test mô phỏng hai episode dài khác nhau với terminal reward được giữ lại, kiểm return `[10, 3]`, telemetry cuối và số observation được tính. Test replay kiểm bản copy terminal observation và ring wrap. Reviewer **chỉ đọc** các test đó. Thông tin RED rồi GREEN/20 tests đạt do tác tử triển khai báo lại không được coi là một lần chạy độc lập của reviewer này.

Terminal `next_obs` của replay vẫn được lấy trước autoreset. `hop_observation95_v365` và `compact_peer_distance_v370` tạo tensor mới bằng `torch.cat`; runner lưu nó riêng và chuyển collector sang `info['reset_obs']`. `JointReplay.add` copy dữ liệu vào storage riêng.

## 2. Đối chiếu learner với tài liệu

| Điểm được kiểm | Kết quả đọc code và tài liệu |
|---|---|
| Gaussian scale của MASAC | `softplus(v + log(expm1(.99))) + .01`: floor **0.01**, scale tại input 0 bằng 1. Tài liệu phân biệt floor này với extractor clamp `1e-4`. |
| Target entropy | Alpha continuous dùng `log_prob - cont_dim`, tương ứng target entropy explicit **`-cont_dim`**. Tài liệu không tuyên bố giống nhánh auto của TorchRL v0.10.0. |
| Entropy MASAC | Log-prob cộng theo continuous dimensions của từng agent; target không cộng entropy cả team vào từng Q. Actor dùng joint current actions và group mean như convention đã công bố. |
| Independent critics | `independent_or_shared_loss` chia từng cột agent cho số valid samples của chính cột rồi cộng losses. Không dùng mẫu số valid toàn nhóm cho critics độc lập. |
| MATD3 actor | Thay action của riêng agent i bằng policy hiện tại, giữ teammate replay actions detach. Actor độc lập cũng dùng chuẩn hóa own-agent. Không tuyên bố gradient parity với joint objective của BenchMARL MADDPG. |
| MASAC actor độc lập | Vẫn là joint group objective; tài liệu đã ghi rõ ngoại lệ này, không gán quy tắc MATD3 own-agent loss cho MASAC. |
| TD3 cadence | Actor/targets theo `policy_delay`; pending critic mask tích lũy qua các critic updates trước lần target update. |
| Tanh và log density | Native `torch.tanh`, stable log-Jacobian từ raw Gaussian sample. Tài liệu không gọi đó là bản sao custom `safe_tanh` của TorchRL. |
| Chống saturation | Soft raw-logit penalty là biến thể explicit, không phải hard bound; không hứa sat99 bằng 0 hay hội tụ. Không đồng nhất nó với penalty flat distribution parameters trong source MATD3 TF1. |
| Checkpoint | Dữ liệu checkpoint được deepcopy; semantic config kiểm khi restore. Phạm vi được ghi là learner/optimizer/counters/CPU Torch RNG, không phải World/replay/collector checkpoint đầy đủ. |

`disc_dim=0` là nhánh continuous. Nhánh UAV `disc_dim=8`, route masks và ST-Gumbel là phần mở rộng được công bố riêng. Actor/replay/critic dùng box commands; mapping vật lý thuộc World. Default hidden Tanh 256×2 và shared networks được mô tả đúng. Observation normalization là tùy chọn; runner online chỉ observe warmup, offline fit một lần rồi giữ cố định.

## 3. Nguồn và giấy phép

`SOURCE_MAP.md` giữ URL/commit/blob cho BenchMARL, TorchRL, MATD3/TD3 tác giả và TensorDict. `REFERENCE_PROVENANCE_REVIEW.json` hiện ghi **MIT** cho cả BenchMARL và TorchRL. Nội dung thực tế của hai LICENSE trong `reference/benchmarl/LICENSE` và `reference/torchrl/LICENSE` đều là MIT; không có mâu thuẫn BSD/MIT trong những mục đã kiểm.

`THIRD_PARTY_NOTICES.md` giữ thông báo MIT cho BenchMARL/TorchRL và bản tham chiếu Scott Fujimoto; không tự áp giấy phép đó lên toàn bộ source khác. Không có bản nguyên TensorDict trong danh sách file tham chiếu đã đọc.

Hai file tạm sau vẫn tồn tại trong working tree và **không được đưa vào bản phân phối** theo chính notices:

- `reference/root/original_MATD3_TF1.py`
- `reference/root/original_MATD3_README.md`

Có thể giữ URL, commit/blob/hash và phân tích riêng. Không suy quyền phân phối nguyên source chỉ từ việc repository công khai. Việc loại file phải được xác minh lại trên manifest ZIP cuối; lượt này chưa có ZIP để kiểm.

Hai tài liệu được rà soát không tuyên bố tuyệt đối rằng runtime không import learner cũ. Lưu ý provenance adapter có câu `extract adapter without learner imports`: nên hiểu/sửa rõ là **không có direct learner imports trong adapter**. World bên ngoài vẫn import gián tiếp `HelloPowerMATD3V337` và `HybridMATD3V344` qua các script helper; runner mới không khởi tạo hay huấn luyện những learner đó.

## 4. Giới hạn còn mở

- Một seed và budget hữu hạn phục vụ prototype; không xác nhận hội tụ, mức cải thiện nhiệm vụ, độ bền đa seed hoặc CUDA World.
- Saturation tại các mốc log không chứng minh mọi update giữa hai mốc đều có cùng mức saturation. Sat99 khác endpoint FP32 đúng ±1 và khác đạo hàm tanh đúng 0.
- Rà soát này không kiểm chứng mọi điều kiện động của simulator, hiệu năng, full-session resume hoặc mọi cấu hình có thể tạo qua API.
- `CPUWorldAdapter.reset(seed=...)` chưa có contract reseeding như Gym: caller hiện tại tạo World mới với seed qua constructor. Không dùng method đó để khẳng định reseed/resume khác seed đã được hỗ trợ.
- Hash source World của runner có phạm vi patterns được khai báo; nó không phải hash mọi file của repository. Resolved World parameters được lưu riêng.

## 5. Snapshot tài liệu/code đã đọc

SHA256 giúp nhận diện đúng phiên bản của kết luận tĩnh này; nếu code thay đổi sau đó cần đối chiếu phần thay đổi.

| File | SHA256 |
|---|---|
| `SOURCE_MAP.md` | `012cfbff48f49c18b7e0fc47eeb3e8ece4c3ee763474cc3f87f8a9d5daa8cb66` |
| `THIRD_PARTY_NOTICES.md` | `afd0d6516813884bc7aa26285e039036a26c85ba1723a159bcb9ea8e860bd47d` |
| `src/uav_baselines/run_world.py` | `e5b934668e03e2ce30fb019ca298d44eca00b1aaf2ac0db45f771495e59c5bb3` |
| `src/uav_baselines/networks.py` | `34fd23809ce0054530318f7fc49a8b8f4b07bec851ff03cb26ec1a2739193735` |
| `src/uav_baselines/common.py` | `e2ce4bcf9de50cb20ea5b225a7c9ee69b46fb9a3de12c6ba7950171514edbd83` |
| `src/uav_baselines/matd3.py` | `8248102c8e50a8d2d3badef254bd1b88d382badd850213da63a68d43e0bc87d4` |
| `src/uav_baselines/masac.py` | `96de1838a4638381a0530ef8be5f6feb7ffbd04e9be9cf5bf139fb0b10a601cd` |
| `reference/REFERENCE_PROVENANCE_REVIEW.json` | `f617c4f52cdbef1192fdf4193245fa3ff514672a3b2ccfd4a44cb45fab36fcc5` |

