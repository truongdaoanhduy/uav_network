# V192 — Parameter sharing (shared actor) cho 6 UAV, MATD3 và MASAC

## Mục đích

Thực hiện một ablation riêng `experiment/v192-parameter-sharing-ctde-20261201` để kiểm tra kiến trúc **6 UAV chia sẻ một actor**, tương tự nguyên lý parameter sharing của FASTGRID/V9. Không chỉnh sửa bất kỳ dòng nào trong frozen `canonical_continuous.py`, kịch bản V157, 2 action XY, reward, MAC/PHY, DS belief hay safety shield. Toàn bộ chức năng V191 lossless TRAINING/EVAL telemetry được giữ nguyên.

Bản độc lập V183/V191 vẫn là baseline mặc định. V192 bật bằng `--parameter-sharing` ở launcher, hoặc `--share-actor-parameters` ở worker. Đây là **thay đổi về cách tối ưu policy và số tham số**, không chỉ thay đổi cách ghi log/biểu đồ. Vì vậy phải train một run mới để có EVAL hợp lệ. Không thể lấy checkpoint actor độc lập của V183 và coi đó là shared actor.

## CTDE: mô hình nào chia sẻ?

| Thành phần | Independent V183/V191 | Shared V192 |
|---|---|---|
| Actor (mỗi UAV nhận obs riêng 553 dim) | 6 actor độc lập | **1 actor dùng chung cho 6 UAV** |
| Actor Adam optimizers | 6 | **1** |
| Actor update | Mỗi agent có loss/update riêng | **Mean của 6 agent losses → 1 backward + 1 Adam step** |
| MATD3 target actor | 6 bản target | **1 target actor duy nhất**, Polyak một lần |
| Centralized critics | 6 bộ twin Q | Giữ 6 bộ twin Q độc lập |
| MASAC alpha/entropy | 6 alpha | Giữ 6 alpha riêng; một shared stochastic actor |
| Hành động | [vx,vy] riêng từng UAV | [vx,vy] riêng từng UAV; cùng weights, observation khác nhau |
| Replay batch, shield, reward | Frozen | Frozen |
| Actor checkpoint | `v87_canonical_continuous_{algorithm}` | `v192_shared_actor_{algorithm}`, state của 1 actor |
| Deferred Val100/Test1000 | Actor-only checkpoint thật, seed cố định | Tương tự, loader nhận shared format và giữ alias thật |

MATD3 shared loss theo batch B và UAV N=6:

`L_shared = (1/N) * sum_i[-mean_b Q1_i(s_b, a_{b,-i}, pi_shared(o_{b,i}))]`

Đối với MASAC, `L_shared = (1/N) * sum_i mean_b[alpha_i * log pi_shared(a_i|o_i) - min(Q1_i,Q2_i)]`.

**Không dùng 6 Adam độc lập trên cùng weights.** Điều này tránh sáu lần cập nhật tuần tự và sai lệch trạng thái optimizer. Không có action UAV-ID mới; observation 553 chiều vẫn y nguyên, nên policy dùng những feature local hiện có để phân biệt UAV. Nếu observation của hai UAV hoàn toàn giống nhau, deterministic action sẽ giống nhau.

## Số tham số (cấu hình thật hidden 256×256)

- MATD3 independent: 12,274,200 trainable; shared: **11,233,550** trainable; giảm **1,040,650** (5 actor × 208,130 tham số).
- MASAC independent: 12,277,290 trainable; shared: **11,234,070** trainable; giảm **1,043,220** (5 actor × 208,644 tham số).
- Centralized critics không thay đổi số tham số. MATD3 target actor cũng chỉ còn một bản; target networks không được tính vào trainable params.

Bộ `model_parameter_counts` ghi `actor_shared_flag` (1/0), `actor_unique_networks` (1/6) và `model/trainable_parameters_total` (giá trị thực); schema W&B không nhận trường chuỗi trong scalar summary nên tên kiểu sharing nằm ở `execution_plan.json` và actor-only checkpoint.

## Cách chạy

Notebook Kaggle mới (dry-run an toàn mặc định):

`/home/aduy/Downloads/UAV_V192_E4096_B8192_SHARED_ACTOR_T4X2.ipynb`

Biến `SHARE_ACTOR_PARAMETERS=True` mặc định trong notebook để chọn variant; `RUN_FULL_FLOW=False` nên chưa thuê GPU/chưa training. V191 data journals vẫn bật. Có thể đặt `SHARE_ACTOR_PARAMETERS=False` để ablation giữ 6 actor độc lập dưới cùng code V192.

Chạy dry-run từ repo với 6 UAV E4096 B8192, seed44:

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --parameter-sharing --offline-ok
```

Để chạy bằng GPU trên Kaggle/Vast, chỉ bật `RUN_FULL_FLOW=True` sau khi smoke test CUDA/Warp, HF/W&B và kiểm tra dung lượng disk. Flag này tạo fresh run với Actor100/paired-Val100/Best/Test1000; không sửa run đã có. MASAC dùng `--algorithm masac`.

## Quy trình so sánh khoa học

- Cùng V157 1 km², 6 UAV, 15 mục tiêu, altitude 50 m, 2 action XY, horizon1000, reward, shield, seeds, replay setup, update budget, E4096/B8192.
- Hai arm `shared=False` vs `shared=True`, cùng số episodes hoàn thành. Theo dõi return, discovery, GCS delivery, coverage, full15 success, actor gradient norms, shield correction cost, parameter count và VRAM.
- Đọc TEST1000 **chỉ cho best Val100 checkpoint**, không chọn model bằng test.
- Dữ liệu TRAINING gốc (episode/step reward/optimizer) có thể đổi sampling/window 32/64/128 sau training với V191.

## Giới hạn kiểm chứng

CPU unit tests: parameter alias, one Adam step, target/critic separation, deterministic per-UAV actions, save/load roundtrip, exact CPU EVAL checkpoint parity và launcher opt-in. Các tests hồi quy đều chạy trên Python/PyTorch CPU ở máy Sandbox. **CUDA unavailable** ở Sandbox hiện tại. Chưa xác nhận CUDA/Warp fullflow 4096 envs hay learning improvement; phải chạy GPU smoke thực và Val100 trước khi kết luận shared actor cải thiện policy.

Dù chia sẻ actor, việc học tốt lên không được bảo đảm. Actor gradient và safety shield plateau của V183 có thể vẫn xảy ra; cần đo trên cùng benchmark.
