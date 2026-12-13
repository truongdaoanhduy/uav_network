# V395: Học độc lập HELLO/DATA/ACK, mỗi công suất RF tối đa 0,100 W

**Gốc:** Git commit 5ac7855d0ea54c669b00ffde9e2da625785af3ed.
**Nhánh sửa mới:** fix/v395-three-learned-rf-100mw-20261212.
Bản gốc vẫn giữ nguyên; không gộp sửa lỗi V399R1/V401.

## Action và mạng vật lý

Điểm chạy: baselines_clean/unified_e2e_train_eval_2xt4.py.
Default mới: --algo matd3, --obs-dim 91, --cont-dim 5, --disc-dim 8.
Dùng --algo masac cho canonical MASAC.

Mỗi UAV (sáu UAV) xuất continuous [XY_x, XY_y, P_HELLO, P_DATA, P_ACK].
Ba công suất RF độc lập; mỗi action normalized a ∈ [-1,1] được mã hóa:

    P_W = 0.025 + (clip(a,-1,1)+1)*0.5*(0.100-0.025).

a=-1 → 25 mW; a=0 → 62.5 mW; a=+1 → 100 mW.
Đây là trần 100 mW, không ép tất cả UAV luôn phát ở 100 mW.
GCS không phải Actor UAV và dùng ACK/GCS HELLO reference fixed 100 mW.

Action route rời rạc là 0=SILENT, 1..6=UAV0..5, 7=GCS.
PHY/MAC ACK và application E2E ACK do MAC tự phát. Actor không có TX-ACK
discrete action; nó học mức công suất (receiver-owned) tại thời điểm ACK
được phát. P_HELLO/P_DATA là công suất các khung TX tương ứng.

Actor observation 91D: local 47 + 5 peers × 6 = 30 + mission mask 3
+ RF prior HELLO/DATA/ACK 3 + route legality mask 8.
Feature của peer chỉ lấy từ HELLO đã PHY/MAC giải mã; không dùng peer truth.
Nếu ép --cont-dim 4 --obs-dim 90, đây là ablation ACK fixed lịch sử,
không phải cấu hình ba công suất đều học. Old checkpoint 4D90D không tương
thích shape với 5D91D.

Đối với World Neighbor82 khi learned ACK bật, OneHopWorldV365 chặn HELLO,
DATA vượt 100 mW khi strict=True và clamp [25,100] mW trên tensor khi
strict=False (không thêm GPU host sync). Receiver ACK cũng clamp [25,100] mW.
mission_v80.py chuyển full-step worst-case reserve của profile này
từ trần legacy 500 mW sang 100 mW, tránh retire pin quá sớm do reserve giả.
Các thí nghiệm radio cũ dùng max500 mW vẫn tồn tại cho lịch sử.

## Bốn khái niệm trong câu hỏi (giải thích, không sửa tại nhánh này)

### 1. Xue AoI theo từng mẫu

Dữ liệu sinh lúc 10s nhưng tới GCS lúc 40s có age30s dù gói vừa nhận.
Với eta=.02/s, discount exp(-eta*age) tại tuổi30s là khoảng .5488.
Nếu hai mẫu có timestamp khác nhau thì phải giảm trọng số riêng từng mẫu,
không lấy một timestamp của batch rồi coi tất cả giống nhau.

V395 YAML gốc ds_aoi_eta=0.0 và raw counts, nên thiếu đầy đủ per-sample
timestamp/provenance/discount. blackout_aoi_steps trong V395 là số bước UAV
nằm trong blackout, không phải packet age GCS hay sample age.
Muốn sửa cần per-sample timestamp bounded ledger, duplicate/retry/ACK controls,
AoI CPU/CUDA parity và kiểm chứng công thức nguồn Xue. Không chỉ đổi eta.

### 2. Collision KPI (không phải metric impact)

World reward kernel zhang_no_shield_v284.py lưu safety_reason theo bit:
1 = ra ngoài map 1000×1000; 2 = vào building; 4 = gần UAV khác
hơn ngưỡng safety50m. Unified runner V395 tính
   collision = ((safety_reason & 7) != 0).
UAV ra ngoài map không đụng vật cản vẫn bị tính collision!
Nên tách out_of_bounds / building_violation / separation_violation và
đặt tên geometry-risk thay vì physical impact. Muốn đo va chạm thật cần
kiểm cả swept trajectories, không chỉ endpoint.

### 3. Energy KPI: pin bị xóa ≠ joule đã tiêu

V395 lấy sum(max(B_pre-B_post, 0)) làm energy_j. Nếu preflight quyết định
retire UAV, commit_retirement_v383 đặt battery=0 và ghi phần pin còn lại
vào step_retired_writeoff_j. Ví dụ pin đầu 500J, tiêu vật lý20J,
writeoff480J, phép trừ pin sẽ báo500J. Do đó energy metric bị inflated.
Nên đo riêng physical flight+radio energy và retired_writeoff_j. Có
thể lấy (battery_before-battery_after-writeoff) làm phép kiểm cơ bản,
nhưng cần kiểm tra Kahan compensation, edge case termination và resets.
Nhánh này chỉ sửa power preflight 100mW, CHƯA thay KPI computation.

### 4. Replay boundary overwrite

Replay chính lưu (time T, env E, N UAV, obs); next_obs khi episode done
phải là ảnh chụp TRƯỚC reset. Vì vậy cần boundary_next_obs ring riêng,
dung lượng F=32768 mặc định (ngoài các sink rows per-env).
Nếu quá nhiều terminal/truncation phát sinh trước khi replay chính thay
transition cũ, boundary ring ghi đè next_obs của transition còn sampleable.
Nguồn kiểm boundary ID, valid_mask, thử resample ba lần; nó có thể loại
mẫu invalid, KHÔNG thể phục hồi các next_obs đã bị ghi đè. Đây là giới
hạn lossless của replay khi terminal churn cao, không phải mạng packet.
Muốn sửa phải sizing buffer theo tỷ lệ done, thêm capacity hoặc layout
cho next_obs, đo boundary_overflow và post_resample_invalid trước.

## Chạy hai learner canonical trên World thật bằng CPU

Từ thư mục mã nguồn đã giải nén (đã cài Torch/NVIDIA Warp):

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
    python baselines_clean/unified_e2e_train_eval_2xt4.py \
      --algo matd3 --mode single_gpu --device cpu --num-envs 2 \
      --outer-steps 8 --warmup-outer-steps 2 --horizon 12 \
      --replay-steps-per-env 16 --boundary-capacity 16 \
      --batch-size 4 --utd 1 --eval-envs 0 --eval-interval 0

MASAC: đổi --algo matd3 thành --algo masac. Test source tại
tests/test_v395_three_rf_100mw_contract.py.

**Chưa chạy CUDA full World** vì môi trường Sandbox hiện không có driver CUDA.
Không tuyên bố multi-seed convergence hoặc Xue AoI/collision-energy KPI/replay
boundary overwrite đã được sửa.


## Bằng chứng kiểm thử ngày 12/12/2026

Python tại Sandbox: Torch 2.7.1+cu126, Warp 1.18.0, pytest 9.1.1;
torch.cuda.is_available()=False (không thể xác minh CUDA).

- Test RED trước khi sửa parser: test default expected MATD3/5D/91D FAILED
  vì V395 gốc mặc định FastMATD3/4D/90D.
- Test GREEN sau sửa: 30/30 CPU tests đạt trên nhóm
  three_rf_100mw_contract, V395 Track3 trainer, V392 learned ACK CPU,
  V395 Track2 algorithm contracts.
- Regression mở rộng: 118 passed / 1 failed. Test FAIL tên
  test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav
  tại tests/test_v365_optional_one_hop_power.py:207, stats_gcs=1 thay vì 0.
  Chạy lại duy nhất test này trên đúng source V395 original 5ac7855
  (KHÔNG có patch 3RF) cho kết quả FAILED 1 == 0. Như vậy đây là
  lỗi DSDV historic đã tồn tại, không phải hồi quy do ba RF learned.
- World thật CPU smoke MATD3: 2 World × 8 outer steps, 6 learner updates,
  checkpoint policy optimizer và full-session đã lưu, PASS.
- World thật CPU smoke MASAC: 2 World × 8 outer steps, 6 learner updates,
  checkpoint policy optimizer và full-session đã lưu, PASS.
- Cả hai smoke chạy World Neighbor82 CPU Warp thật, KHÔNG phải synthetic.
- Full CUDA World và experiment dài nhiều seed chưa chạy vì Sandbox không
  có driver NVIDIA; không nên khẳng định đạt Q1/có hội tụ.

Các file log đính kèm archive, kèm ZIP exact nguồn/commit/base patch.
