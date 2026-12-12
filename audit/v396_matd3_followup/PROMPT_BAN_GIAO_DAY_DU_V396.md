# MASTER HANDOVER PROMPT — UAV NETWORK V396 / MATD3 TANH / CPU + CLORE CUDA

## 0. Yêu cầu của tôi đối với chat tiếp theo

Bạn tiếp tục dự án UAV Network Multi-Agent Reinforcement Learning của tôi từ **source thật và bằng chứng đính kèm**, không viết lại một dự án khác. Tôi gửi prompt này cùng `V396_MATD3_HANDOFF_FULL_SOURCE_20261211.zip`. Đọc prompt và các file được chỉ dẫn, kiểm tra trạng thái hiện tại, rồi thực hiện trực tiếp yêu cầu tiếp theo của tôi. Không bắt tôi cung cấp lại những dữ liệu đã có trong ZIP hoặc trên các máy đã kết nối.

Đây là bản bàn giao ngày **11/12/2026, giờ Việt Nam**. Nó cập nhật và bổ sung bản bàn giao V395 cũ trong `audit/v396_matd3_followup/input_documents/Pasted_text_original.txt`. Các số liệu là trạng thái tại lần đo, không thay thế kiểm tra runtime hiện tại.

Quy tắc bắt buộc:

1. Làm từng việc, từng giả thuyết, từng thí nghiệm một. Không chạy nhiều thí nghiệm hay nhiều agent cùng lúc. Có thể dùng một reviewer theo lượt riêng.
2. Chạy CPU trên Sandbox trước; GPU chỉ dùng máy Clore đã có. Không thuê thêm GPU.
3. Với mỗi lỗi: triệu chứng → tái hiện → nguyên nhân → bản sửa → kiểm thử → kết luận và bằng chứng. Nếu phương án không hiệu quả, tìm lại nguyên nhân và thử phương án khác.
4. Production dùng **Neighbor82**, không khôi phục DSDV. Các test legacy DSDV/source-parity trong repo chỉ là đối chiếu lịch sử, không phải routing production.
5. Strict FP32, không AMP/TF32. Không đổi ngầm baseline, scenario, thuật toán hoặc mục tiêu loss.
6. Giữ baseline V395, toàn bộ lịch sử kiểm toán, log RED/FAIL và các thử nghiệm không thành công. Không reset/checkout làm mất working tree.
7. Không báo CPU PASS thành CUDA PASS; không báo CPU World + CUDA learner thành full CUDA World; không dùng smoke test để tuyên bố hội tụ.
8. Không tự push GitHub. Bản bàn giao trước đã cho phép commit trong đúng worktree sau xác minh, nhưng các thay đổi mới hiện **CHƯA COMMIT**.
9. Đọc AGENTS.md và docs/PROJECT_ENGINEERING_CONTRACT_20261125.md. Không stage các artifact mới như logs, datasets, figures, checkpoints hoặc compiler object vào Git. Những thứ đó được giữ trong ZIP bằng chứng.
10. Nếu cần nghiên cứu, dùng plugin phù hợp, đọc paper/source chính thức và thử trên code. Không tuyên bố đã đọc mọi paper hoặc dùng plugin chưa thực sự gọi.
11. Khi tôi yêu cầu sửa hoặc chạy, làm trực tiếp và lưu kết quả; chỉ hỏi khi thật sự thiếu thông tin không thể suy ra.

## 1. Gói source và thứ tự đọc

ZIP mới là **full source snapshot có thay đổi chưa commit**, không chỉ patch. Gói giữ code, tests, notebooks, third_party/UavNetSim, lịch sử V394/V395, audit mới, fixture replay, log CPU/GPU, hai PDF tôi đã cung cấp và prompt này.

Đọc theo thứ tự:

1. `START_HERE_V396_HANDOFF.md` và `RELEASE_METADATA.json` ở root.
2. `audit/v396_matd3_followup/PROMPT_BAN_GIAO_DAY_DU_V396.md`.
3. `audit/v396_matd3_followup/HANDOFF_REVIEW.md` — có một edge case chưa tái hiện/sửa.
4. `audit/v396_matd3_followup/EXPERIMENTS_SUMMARY.csv` và `.json` — bảng tổng hợp 57 JSON probe; có các lượt đối chứng lặp, không phải 57 thí nghiệm độc lập.
5. `audit/v396_matd3_followup/evidence/` và `evidence/gpu/` — JSON/log thô là nguồn để đối chiếu kết quả.
6. `audit/v396_matd3_followup/TRACKED_CHANGES_FROM_V395.patch` và code hiện tại. Patch này chỉ chứa thay đổi của các file tracked; các file mới nằm đầy đủ trong ZIP.
7. Các báo cáo lịch sử trong `audit/master_domains_1_to_5/`, `audit/track1/`, `audit/track2/`, `audit/track3/`, `audit/v395_four_algo/`, `audit/v395_matd3_gpu/`.

Portable ZIP không chứa Git object database. File `.git` trong ZIP gốc chỉ là pointer tới worktree của máy Sandbox; bản portable lưu nội dung pointer vào metadata và bỏ pointer khỏi root để tránh Git chạy nhầm máy. Git thật vẫn ở Sandbox. Không nói ZIP đã chứa toàn bộ commit graph.

## 2. Repository, máy và trạng thái Git

GitHub: `https://github.com/truongdaoanhduy/uav_network`.

**Sandbox worktree đang sửa:**

```text
/home/aduy/Downloads/UAV_NETWORK_V395_MATD3_TANH_GPU3060_AUDIT_20261211
branch: audit/v395-matd3-gpu-tanh-3060-20261211
HEAD/base: 5ac7855d0ea54c669b00ffde9e2da625785af3ed
```

Tại lần kiểm tra Git thành công cuối cùng, các thay đổi mới vẫn ở working tree, chưa có commit mới và chưa push. Bằng chứng: `evidence/WORKTREE_BEFORE_HANDOFF.json`. Kiểm tra lại trước thao tác Git.

**Baseline hoàn chỉnh giữ nguyên:**

```text
/home/aduy/Downloads/UAV_NETWORK_V395_FOUR_ALGO_E2E_CPU_AUDIT_20261211
/home/aduy/Downloads/V395_4_ALGORITHMS_E2E_FP32_CPU_VERIFIED_FULL_SOURCE_20261211.zip
```

ZIP baseline: 18.941.367 bytes, 4.141 entries, SHA256:

```text
29574a243676ab041409d0b5aa4fe6b9213c4f7dc8a9ea37c79c7ef4fbbcbb0c
```

ZIP gốc đã được chuyển đủ, xác minh SHA và CRC rồi giải nén; không dựng full source bằng cách ghép vài module GPU.

Python CPU đã dùng:

```text
/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
```

Thiết lập chạy CPU:

```bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH=.:research/zhang_xue/src
```

**Clore:**

```text
runtime: /workspace/v395-matd3-gpu
Python: /workspace/.venv-v395-gpu/bin/python
GPU: NVIDIA GeForce RTX 3060 12 GiB, sm_86
driver: 580.196.07; CUDA driver capability: 13.0
CPU: Intel Celeron G3900 2.80 GHz, không có AVX/AVX2/FMA/F16C
results: /workspace/v395-matd3-gpu/results/v396
```

Runtime Clore là tập module phục vụ chạy, **không phải bản full repository**. Source hoàn chỉnh lấy từ Sandbox/ZIP. Bản sửa timing ACK legacy cuối phiên mới nằm ở Sandbox và ZIP; không mặc định coi mọi file mới đã đồng bộ sang Clore.

Sandbox plugin đúng đã được người dùng chọn lại:

```text
app://asdk_app_6b1c056e847c8191a1be5ec71c580aba
```

Các app Sandbox cũ đã bị gỡ từng gây Unknown tool. App mới đã chạy được nhiều lượt test thực tế, nhưng connector thỉnh thoảng trả Internal error. Nếu gặp lỗi, thử lại lệnh nhỏ và tìm action hiện có; không suy luận source hoặc kết quả đã mất. Lần đọc metadata cuối để đóng gói lại gặp Internal error; dùng log các job đã kết thúc để phân biệt với trạng thái kết nối.

Các job khoa học cuối đã kiểm tra thành công đều kết thúc, gồm CPU release gates `9d3d5b24cde7` exit 0 và online Clore `77d399b5de88` exit 0. Khi tiếp tục vẫn kiểm tra process/job list trước khi khởi chạy việc mới.

## 3. Requirements Clore đã cài

Đã thêm `requirements/clore-cu126.txt`; giữ root requirements của môi trường Vast/cu118 theo AGENTS.md. Profile Clore gồm:

```text
--extra-index-url https://download.pytorch.org/whl/cu126
numpy==2.2.6
torch==2.7.1+cu126
PyYAML==6.0.4
warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl
SimPy==4.1.2
pytest==9.2.0
setuptools==79.0.1
wheel==0.45.1
tomli==2.5.0 ; python_version < "3.11"
-e .
-e ./research/zhang_xue
```

Lệnh đã chạy thành công trên Clore:

```bash
/workspace/.venv-v395-gpu/bin/python -m pip install --no-build-isolation -r requirements/clore-cu126.txt
/workspace/.venv-v395-gpu/bin/python -m pip check
```

`pip check`: No broken requirements found. Warp sau cài là 1.18.0+cu12, build CUDA 12.9. Trước cài dùng NumPy 2.5.5 và wheel Warp PyPI build CUDA 13.4. Log trước/sau/install nằm trong `evidence/gpu/REQUIREMENTS_BEFORE.txt`, `REQUIREMENTS_AFTER.txt`, `CLORE_REQUIREMENTS_INSTALL.log`, `CLORE_PIP_CHECK.log`. Không cần cài lại nếu môi trường vẫn đúng; kiểm tra phiên bản trước.

## 4. Baseline, scenario và thuật toán

Bốn thuật toán hiện có: `CanonicalMATD3FP32`, `CanonicalMASACFP32`, `FastMATD3SimbaV2FP32`, `FlashMASACDistFP32` trong `baselines_clean/`. Hai thuật toán sau là biến thể nghiên cứu kết hợp, không được gọi là bản nguyên gốc đã chứng minh tương đương FastTD3/SimbaV2/FlashSAC.

Các lượt đo mới dùng 6 UAV, actor obs 90, continuous 4 chiều (XY, HELLO power, DATA power), discrete 8 nhánh (SILENT, UAV0..5, GCS), alive index 9, RF .025–.1 W.

Effective World của runner trong các lượt online đã đo: **15 targets / 10 buildings / 3 blackouts**, horizon128, altitude100m, FoV100m, vmax40m/s, amax8m/s². AGENTS.md mô tả active scenario V254 **40/20/7**, nên có khác biệt cấu hình cần làm rõ trước nghiên cứu tiếp. Đã lưu `world_configs` thật trong mỗi JSON. Không đổi ngầm sang40/20/7 rồi so kết quả như cùng thí nghiệm.

Phạm vi metric được lưu rõ:

- AoI: blackout UAV age tính bằng steps, không phải GCS data AoI.
- Coverage: GCS true-target coverage.
- Energy: flight + radio battery debit, joule.
- Collision rate: cờ unsafe geometry risk, không phải tỷ lệ va chạm vật lý đã xác nhận.
- PDR: completed valid TTL-matured cohorts; phải xem cả số offered/received và invalid/unmatured cohorts.

## 5. Các sửa đổi đã thực hiện và kiểm chứng

### 5.1. Optional pre-tanh L2 và runner wiring

`baselines_clean/matd3_benchmarl_fp32.py` đã có `pre_tanh_l2_weight=0.0` và `actor(obs, return_pre_tanh=True)` từ phần bàn giao trước. Phiên này kiểm tra lại bằng chạy thực tế, thêm test recovery/gradient/mask và nối đầy đủ tùy chọn vào production runner.

Penalty là lambda nhân trung bình z² trên logits continuous **trước tanh**, có mask alive/valid/learned axes, bỏ RF explicit fixed override. Không dùng atanh(tanh(z)). Khi lambda=0 giữ baseline; không mặc định bật regularization.

Runner `unified_e2e_train_eval_2xt4.py` thêm `--matd3-pre-tanh-l2`, truyền tới factory, train, async eval, dual-seed child, manifest và full-session checkpoint contract. Từ chối giá trị không hữu hạn/âm và tùy chọn MATD3 cho thuật toán khác trước khi cấp phát World. RED 7 fail rồi GREEN.

### 5.2. Optional unit penultimate feature normalization

L2 một mình không giữ được saturation thấp ở1.000 updates, nên đã thử phương án chuẩn hóa đặc trưng trước lớp affine cuối theo paper Björck và cộng sự. Hook thử nghiệm tốt hơn trong stress test; sau đó triển khai native, kiểm tra bit-exact với hook.

File mới `baselines_clean/actor_feature_norm_fp32.py`; config `actor_feature_norm: bool=False`; CLI `--matd3-actor-feature-norm`. Dùng `F.normalize(..., p=2, dim=-1, eps=1e-8)` cho actor và target actor. Giữ parameter names/order bằng OrderedDict. Lớp đặc trưng này cấp đầu vào cho **cả continuous lẫn discrete heads**. Mặc định tắt. Final-layer weights/biases không bị chặn nên không có bảo đảm toán học rằng z luôn nhỏ.

### 5.3. Checkpoint configuration guards

`CanonicalMATD3FP32.load()` trước đó có thể nạp model/optimizer mà bỏ qua sự khác nhau của tùy chọn L2 đã lưu. Nay kiểm tra **trước mọi state mutation**:

- `actor_feature_norm` phải khớp, kể cả weights-only.
- Nếu load optimizer, `pre_tanh_l2_weight` phải khớp.
- Weights-only có thể chủ ý thay lambda; checkpoint baseline cũ thiếu optional keys được hiểu false/0.
- Full-session runner lưu/kiểm tra cả hai tùy chọn cùng source digest.

Guard áp dụng cho các loader này. `load_state_dict()` thô vẫn có thể nạp tensor vì parameter keys được giữ nguyên; cần giữ config và dùng loader có guard.

### 5.4. Warp initialization và provenance

Bản sửa `wp.init()` trước `wp.stream_from_torch()` được giữ và xác minh giúp runtime nhận CUDA, giải quyết AttributeError runtime chưa init. Điều này không giải quyết toàn bộ CUDA World.

Probe GPU cũ từng hardcode SHA source trước L2 ngay cả khi chạy code đã vá. Đã sửa `audit/v395_matd3_gpu/gpu_matd3_offline_real_replay_saturation.py` để hash source thực sự import, dataset và probe. Giữ nguyên JSON lịch sử và lưu source snapshot cũ, không sửa số liệu cũ để làm đẹp provenance.

Một lượt inference mới từng tạm ghi vào tên output lịch sử do script dùng đường dẫn tương đối cố định. Đã tách kết quả mới sang v396 và khôi phục file lịch sử byte-for-byte, SHA `caabee0074c2744f2a83ff5c0975bb14e1b36516ef78a5c427a4948d4b9826ad`. Xem `initial_actor_fresh_recheck_provenance.json`. Khi chạy script legacy này, dùng working directory riêng để không ghi đè lịch sử.

### 5.5. Sửa thêm sai lệch ACK/DATA trong profile đối chiếu legacy

Vòng hồi quy rộng phát hiện4fail/387pass. Chạy riêng bốn ca2/3hop,20/508B cũng fail. Ca2hop20B có DATA retry source1282µs/Warp1283µs và ACK source1604µs/Warp1605µs.

Nguyên nhân đã thu hẹp tới listener probe của direct PHY ACK bị trì hoãn1µs trong profile source-parity. Sửa `_v316_start_source_direct_ack()` ở `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py`: listener due=now chỉ khi `route_mode==2` và `neighbor82_v377==0`; nhánh Neighbor82 vẫn now+1.

Sau sửa:101 test MAC liên quan PASS;391 test hồi quy PASS;8bước Neighbor82 trước/sau khớp bit-exact, maxdiff0. Không khôi phục DSDV production. Không suy rộng bốn ca này thành toàn bộ UavNetSim packet-trace parity.

## 6. Định nghĩa saturation và dữ liệu

Saturation chính = phần trăm đầu ra continuous alive/valid/learned có **|tanh(z)| > .99**, với z là raw pre-tanh logits. Đây là đầu ra trước action projection; không phải mọi giá trị đều là hành động vật lý cuối. Bão hòa cũng chưa tự chứng minh policy sai vì một nhiệm vụ có thể cần hành động biên.

Offline đo trên population replay cố định; online đo trên minibatch replay tại những điểm đã lưu. “Peak” là maximum của các điểm đã đo, không phải mọi update. 0% ở các điểm này không chứng minh không bao giờ bão hòa.

Fixture thật:

```text
World Neighbor82 Warp CPU seed44,64steps×8envs=512transitions
ZIP: audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz
Sandbox original: /tmp/V395_Neighbor82_real_Warp_CPU_64x8_transitions_seed44.npz
Clore: /workspace/v395-matd3-gpu/V395_real_replay64x8_seed44.npz
SHA256: 7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d
```

Các seed44/45/46 offline là **learner seeds trên cùng một dataset World seed44**, không phải ba dataset độc lập. CPU/CUDA có RNG minibatch khác nhau nên không đòi trajectory training bit-exact giữa hai device.

## 7. Kết quả tanh thực tế

### Khởi tạo và tái kiểm tra lịch sử

Inference CUDA trên16env observations thật: max|z|=.22135973, saturation>.95/.99=0%, mean derivative=.9887670; maxdiff logits CPU/CUDA1.4901161e-7. Đã chạy lại. Actor không bão hòa ngay khi init.

Đã kiểm lại5lambda lịch sử tại cùng update indexes: **210 so sánh metric đều khớp chính xác**, maxdiff0. Peaks khác khi log dày hơn không phải regression: lambda.001 peak55.541992→66.463219; lambda.01 peak15.429688→16.674805 khi lấy điểm mỗi20 thay vì40update. Xem `HISTORICAL_COMMON_POINT_RECHECK.json`.

### GPU offline200 updates, batch128,3learnerseeds

| Lambda | Seed44 final saturation | Seed45 | Seed46 |
|---|---:|---:|---:|
|0|50%|50%|53.0111%|
|.001|50%|34.0576%|46.8343%|
|.01|.2360%|10.1318%|1.3265%|
|.1|3.1413%|6.5104%|4.4027%|
|1|.0570%|.3174%|.1139%|

Baseline seed44 sampled peak98.81185% ởupdate120. Ablation cùngseed44: actorLR0→0% nhưng không học; actorLR3e-5→0% ở200; reward×.01→76.14746%; criticLR0→26.171875%. Không có bằng chứng reward scale hay moving critic là nguyên nhân duy nhất.

### GPU offline1.000 updates, seed44

| Cấu hình | Saturation cuối | Max abs(z) cuối |
|---|---:|---:|
|Baseline|73.1527%|11.9811|
|L2=.1|54.7363%|6.0812|
|L2=1|16.5365%|3.5743|
|ActorLR3e-5|25%|5.2542|
|Feature norm|0%|1.7589|
|Feature norm+L2=.1|0%|1.7433|

Baseline penultimate feature norm cuối mean28.7636/max35.497; normalized mean≈1. L2 có direct gradient ngay cả khi tanh FP32 bằng1, nhưng không đủ để giữ saturation thấp lâu hơn trong thử nghiệm này. Giảm actorLR chỉ trì hoãn. Nguyên nhân số học được hỗ trợ là raw logits/feature scale tăng không bị kiểm soát cùng sự suy giảm đạo hàm tanh. Không suy luận rằng mọi actor gradient bằng0 hoặc thuật toán TD3 nguyên gốc sai.

Native feature norm1.000 updates trên3seeds: baseline final73.1527%,62.0850%,78.4342%; cả feature norm và feature norm+L2=.1 đều0% final và0% sampled peak. Native và hook seed44 khớp, có test3update bit-exact cho shared/independent actors. Đây vẫn là fixed replay stress test, không phải hội tụ online.

CPU offline baseline200seed44 final75%; L2=.1 final2.88086%. CPU feature norm1.000seed44 final0%,max|z|1.766914.

## 8. Online World thật: CPU và CPU World + CUDA learner

Cấu hình mỗi lượt:8envs,320 outer steps,warmup32,288 optimizer updates,2.560 env transitions,horizon128,eval4envs.3seeds44/45/46. Các lượt chạy tuần tự.

**CPU toàn bộ:** baseline final75%,100%,74.8698%; hai cấu hình có feature norm đều0% final/sampled peak ở cả3seeds. Return/coverage/PDR/energy đầy đủ trong `evidence/online_cpu_matrix/`. L2=.1 riêng seed44 vẫn27.7669% cuối và return giảm so baseline.

**Clore CPU World thật + CUDA actor/twin-critic/optimizer/replay:**

| Seed | Cấu hình | Sat cuối | Eval return | GCS coverage |
|---|---|---:|---:|---:|
|44|Baseline|100%|-35055.68|.03333|
|44|Feature norm|0%|-34496.80|.05000|
|44|Norm+L2=.1|0%|-28431.38|.18333|
|45|Baseline|100%|-24771.78|.10000|
|45|Feature norm|0%|-34416.88|0|
|45|Norm+L2=.1|0%|-33628.11|0|
|46|Baseline|100%|-35929.63|0|
|46|Feature norm|0%|-25307.12|.38333|
|46|Norm+L2=.1|0%|-22966.80|.25000|

Seed45 chứng minh giảm saturation **không tự bảo đảm tăng return/coverage**. Không chọn lambda “tối ưu”, không tuyên bố cải thiện hội tụ. PDR cũng thay đổi theo offered counts; xem raw JSON thay vì chỉ tỷ lệ.

Dữ liệu nằm ở `evidence/gpu/online_cpu_world_cuda_learner/`. Chín lượt job77d399b5de88 exit0. `gpu_world=false`; bridge có copy CPU/GPU tường minh. Không gọi pipeline này zero-sync hoặc full CUDA World.

## 9. Điều tra SIGILL trên Clore và workaround

Clore Celeron thiếuAVX/AVX2/FMA/F16C. World CPU crash SIGILL/exit132 ở kernel reset. Đã thử fresh cache, `cpu_compiler_flags=''` portable và wheel cu12; các đối chứng vẫn crash.

Source compiler Warp1.18 đã cài tự thêm `-target-feature +f16c` trênx86. Disassembly reset object có lệnh AVX nhưvxorps/vmovups ymm/vmovss/vaddss. Đã lưu object, disassembly, CPU flags và excerpt source. Bằng chứng hỗ trợ nguyên nhân nhóm **JIT phát instruction không được CPU hỗ trợ**; chưa bắt fault PC để khẳng định duy nhất instruction F16C nào gây lỗi.

Workaround audit `experimental_cpu_target_guard.py`: wrap build_cpu, tạo bản generated.cpp có clang function target `no-avx,no-avx2,no-f16c,no-fma`, tắt precompiledheaders, giữ nguyên installed wheel và kernel source. Bắt buộc dùng cache riêng vì Warp source hash không bao gồm wrapper. CLI yêu cầu opt-in; chưa được coi là production fix, chưa harden mọi version/platform/cache misuse.

Cache đã dùng `/workspace/v396-cpu-noavx-attribute-cache`. Với cùng wheel cu12: control portable crash, no-AVX guard chạy8bước realWorldE2 thành công; coldcompile≈126.07s,warm≈1.17s. So với Sandbox CPU reference, maxdiff1.1920929e-7,allclose1e-6,khôngbitexact. Đây là CPU World / CPU World parity, không phải CUDAWorld parity.

Sau requirements install:18 test gồm numeric CUDA contracts và real CPUWorld→CUDA bridge PASS trong6.75 s. Bridge kiểm terminal/reset/obs/reward/info bằng World thật. Bridge là audit-only và chưa được hỗ trợ như full-session checkpoint API production.

## 10. Full CUDA World: vẫn chưa PASS

Điểm nghẽn: monolithic MAC kernel `mission_v79_reset_obs.py::step_v67_masked` gọi `events_v67.py::_step_v67_lane`. Generated CUDA≈1.07MB/26k dòng; PTX default cu12≈10.54MB.

Đã thử riêng từng cách, có stack/log:

- PyPI Warp CUDA13.4 trên driver capability13.0; compile/load không hoàn tất trong budget.
- Official cu12 wheel: NVRTC có thể build PTX, nhưng driver PTX-JIT load vẫn rất lâu.
- optimization0/1, max_unroll1, forward-only, forcedCUBINopt0.
- `wp.set_module_options` để invalidate module hash đúng cách. Hai thử nghiệm đầu chỉ mutate options trực tiếp không có hiệu lực đầy đủ; log có nhãn riêng, không dùng làm bằng chứng bác bỏ setting.
- Noinline5barriers làm PTX nhỏ hơn nhưng boundedrun vẫn timeout.
- Noinline39files/156functions: trialcopy riêng, chưa đưa vào production. Budget240s đã dùng≈145s cho các module trước MAC, MAC chỉ được≈94s. Không đủ để kết luận phương án này vô hiệu tuyệt đối.

Các boundedruns thường180/240s,exit124. Chúng chứng minh chưa hoàn tất trong ngân sách đã chạy; không chứng minh deadlock vô hạn. CPU biên dịch một core cao/GPUutil0; cần tách thời gian NVRTC với PTX-JIT load. Không tiếp tục chỉ tăng timeout mà không đo stage hoặc kiểm codegen.

Trial copies Clore: `/workspace/v396-noinline-trial`, `/workspace/v396-noinline-all-trial`; isolated wheel `/workspace/v396-warp-cu12`; cache `/workspace/v396-warp-cu12-cache`. Patches và manifest trong `evidence/gpu/TRY_MAC_BARRIERS_NOINLINE.patch`, `TRY_NOINLINE_ALL.patch`, `TRY_NOINLINE_ALL_MANIFEST.json`. Chưa chạy warm-cache noinline600s ở cuối phiên. Nếu thử tiếp, đó là đề xuất chưa thực hiện, không phải kết quả PASS.

## 11. Kiểm thử cuối và phạm vi lịch sử

Fresh results:

- Full collection:3.920 tests collected, không collection error, không có nghĩa3.920 tests đã chạy PASS.
- Selected Domains/Tracks/V395/V396/baselines: ban đầu4 failed / 387 passed; sau timingfix **391 passed**,0 failed/errors/skips,126.11 s. Có JUnit XML.
- MAC targeted saufix:101passed.
- Bốn thuật toán realNeighbor82CPU smoke:4/4 PASS,E2,8outersteps,6updates,H12.
- Bốn thuật toán full-state splitresume4+4so8:4/4 PASS; so learner,optimizer,World,obs,RNG và meaningful replay slots. Không so các torch.empty slot chưa ghi.
- Neighbor82CPU8bước trước/saulegacyfix:bitexact,maxdiff0.
- Historical111evidence verifier PASS: kiểmID,trạngtháilịch sử,path/hashbằngchứng, không phải tái chứng minh mọi mục về mặt khoa học.
- Các RED/GREEN riêng L2/runner/feature norm/recovery được giữ;17 CUDA contract tests và18 post-install tests có scope numericCUDA +controlmetadataCPU, không gọi mọi dòngtest đều chạy trênCUDA.

File chính: `GREEN_FINAL_DOMAINS_TRACKS_AND_FOUR_ALGO_CPU.log`, `FINAL_CPU_JUNIT.xml`, `CPU_RELEASE_GATES.json`, `fresh_four_algo/`, `NEIGHBOR82_BEFORE_AFTER_LEGACY_FIX.json`, `HISTORICAL_111_EVIDENCE_FINAL.log`.

Lịch sử full repo:163auditrecords/142uniqueIDs gồm111Domain,21Track1(overlapDomain),31Track2. Domain111 trạngthái lịch sử90CPU_PASS,15PARTIAL_CPU_PASS,4DEFERRED,1REJECTED_CONFLICT,1NOT_REPRODUCED. Không nâng tất cả thànhclosed. Bản per-record adjudication V396 mới cho toàn163 mục **chưa hoàn tất**; dùng nguyên bản lịch sử và fresh test scope bên trên. Không tuyên bố đã sửa hết mọi lỗi trongrepo.

## 12. Phát hiện mới từ review, chưa sửa

Reviewer độc lập theo lượt riêng đã đọc source/diff/evidence, không chạy test và không sửa code. Không tìm blocker trong cấu hình đã đo. Có edge case:

`power_cap_w == p_min_w` được adapter cho phép, làm `power_scale=0` và RF vật lý hằng số, nhưng `learned_cont_mask` vẫn coi RF không explicitfixed là learned. KhiL2 > 0 vẫn phạt RFlogits dù chúng không ảnh hưởng hành động vật lý. Đây là **static finding, chưa RED/GREEN, chưa áp dụng patch**. Các thí nghiệm cap .1 / min .025 không bị ảnh hưởng. Nếu sửa: tái hiện, kiểm penalty/gradient, xem xét mask `power_scale > 0`, rà ảnh hưởng MASAC/sharedadapter rồi regression.

## 13. Lỗi/giới hạn còn mở và việc cần làm tiếp

1. Hoàn tất commit source/tests/config/docs trong đúng Sandbox branch sau khi xem status; chưa commit ở snapshot này. Không stage log/hình/fixture/compilerobject; không push.
2. Nếu tôi yêu cầu xử lýedgecaseRFzero-range: thực hiệnRED→fix→GREEN trước kết luận.
3. FullCUDAWorldcompile/load chưaPASS. Cần tiếp tục điều tra kernel/codegen/JIT, kiểmCPU/CUDAparity nếu thaykernel, rồi mới gọi đó là full CUDA training.
4. No-AVXguard/CPU-CUDAbridge chỉaudit, cần hardening/cache/version/lifecycle nếu muốnproduction; chưa có checkpoint contract cho bridge.
5. Chưa xác minh2×T4, Kaggle, E1024, B2048, replay 1.000.448 slots,throughput/VRAM quy mô đó.
6. Replay boundary overflow vẫn chưa lossless; checkpointsAdamcũ chưa có bitexactmigration sang maskedoptimizer.
7. Chưa chứng minh upstream parity toàn diện BenchMARL/FastTD3/FlashSAC/SimbaV2 hoặc mọi traceUavNetSim.
8. Chưa long-horizon training/convergence, chưa policy final eval đủ rộng; featureNorm có thể tái bão hòa ngoài miền đã đo. Returnseed 45 đã xấu đi nên không tự bậtdefault.
9. Scenario40/20/7theoAGENTS vsrunner15/10/3cần xác minh/chủ ý chọn trước nghiêncứumới; metricGCSAoi chưađượcđo.
10. Source và log Clore/Sandbox có thể khác mức đồng bộ; ZIP là snapshot đầy đủ đã thu về. SoSHA trước khi chạy, không ghi đè source mới bằngruntimeGPUthiếufile.

## 14. Lệnh tái hiện

Từ root repo, dùng đúngPythonmôi trường và PYTHONPATH ở mục2. Các lệnh tạooutputmới, không ghiđèlịch sử.

```bash
# Fresh CPU regression thuộc phạm vi đã kiểm
python -m pytest -q tests/test_v394*.py tests/test_v395*.py tests/test_v396*.py baselines_clean

# Real four-algorithm smoke/resume: wrapper đổi duy nhất thư mục output,
# giữ nguyên scientific commands của historical gate.
python audit/v396_matd3_followup/replay_historical_cpu_gates.py smoke
python audit/v396_matd3_followup/replay_historical_cpu_gates.py resume

# CUDA learner fixed real replay, native unit feature normalization
python audit/v396_matd3_followup/measure_matd3.py \
  --mode offline --device cuda:0 --seed 44 --updates 1000 --every 100 \
  --dataset audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz \
  --data-origin real_neighbor82_cpu_warp_seed44_random_actions \
  --actor-feature-norm --weight 0 --out /tmp/new_matd3_offline_seed44.json

# Real CPU World + CUDA learner, Clore experimental CPU ISA workaround
python audit/v396_matd3_followup/measure_matd3.py \
  --mode online --device cuda:0 --world-device cpu \
  --experimental-cpu-no-avx --warp-cache-dir /workspace/v396-cpu-noavx-attribute-cache \
  --seed 44 --envs 8 --outer-steps 320 --warmup 32 --horizon 128 \
  --actor-feature-norm --weight 0 --out /tmp/new_matd3_online_seed44.json

# Production CPU runner flags, baseline remains available by omitting both flags
python baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo matd3 --use-warp-world --mode single_gpu --device cpu \
  --num-envs 8 --replay-steps-per-env 512 --batch-size 128 \
  --outer-steps 320 --warmup-outer-steps 32 --horizon 128 \
  --eval-envs 4 --eval-horizon 128 --eval-interval 320 \
  --matd3-actor-feature-norm --matd3-pre-tanh-l2 0 --seed 44
```

Wrapper lịch sử ghi vào fresh_four_algo cùng tên; nếu cần giữ mọi rerun, đổi/copy thư mục output trước. `run_cpu_release_gates.py` cần các file reference trong gói. `summarize_results.py` chỉ đọcJSON để tạoCSV/plots, không huấn luyện.

## 15. Source hashes và nghiên cứu đã dùng

SHA hiện tại của source đã đo:

```text
MATD3: be4b0f7ee587db9735b2f264468887d01144fb093663ff2552d3a5675a4e8458
runner: 4fad873f124bc82ec07dd4930d7d894ed0a194aa8b9f4a8b86ccf2ab0abbd0ce
feature norm helper: 3df9fc633e543ad2bff8964dac01555797848bcb3a5ee80f6ffe172403ba3d20
legacy ACK file after fix: 5c5af4b544ef0f44f85f89d4b3d93156ced66ab63c76942215a5830e13aadefe
```

MATD3 pre-L2 baselineSHA680a5fd6d39a9d3ab5882b707669de8e15cf872d3604c32044fd35df59458b38; L2-onlySHA698d9f023e49db618a75f135d941a10d32afd5f55e2ddcfb038cdfaa7bd2685c. Các giai đoạn dùngprobe/sourcehashkhácnhau; không gán hashcuốiphiêncho mọi thí nghiệm cũ. Xem source_snapshots và JSON từnglượt.

Nguồn chính đã đối chiếu:

- Björck/Gomes/Weinberger, *Is High Variance Unavoidable in RL? A Case Study in Continuous Control*, ICLR2022, arXiv2110.11222. Section4.1: chuẩn hóa penultimate features và pre-tanh regularization. https://arxiv.org/abs/2110.11222 ; https://www.cs.cornell.edu/gomes/pdf/2021_bjorck_arxiv_variance.pdf . Không chuyển hệ số paper sangbàiUAV như một optimumđãchứngminh.
- Henderson và cộng sự, *Deep Reinforcement Learning That Matters*, arXiv1709.06560: https://arxiv.org/abs/1709.06560 . Dùng để đặt giới hạn kết luận từ ítseed/shorttraining.
- TD3 official source: https://github.com/sfujim/TD3 . Không tuyên bố toàn bộ hybridMATD3đãoperatorparityupstream.
- NVIDIA Warp1.18 configuration/optimization và installedcompiler source; https://nvidia.github.io/warp/v1.18/user_guide/configuration.html . Compiler build/load phải phânbiệt.
- HaiPDF tôi cung cấp có trong input_documents. XueElectronics2026 DOI10.3390/electronics15091875; ZhangTIV DOI10.1109/TIV.2024.3352581. DCDDPGtrongpaperZhang không tự động bằng TD3twin-min; không dùng haiPDF làm bằng chứng trực tiếp rằngfeatureNorm đã cải thiện MATD3nhiệm vụ.

Plugins/capabilities đã dùng hoặc thử: Sandbox,Clore,GitHub,Context7,Exa,NVIDIA skillcatalog,Firecrawl,websearch,Octen,Parallel,alphaXiv,Consensus,Tavily,SciSpace,Undermind,Superpowers systematic-debugging/verification và EGM. Liner bị `payment_method_required`, chưa kíchhoạt/trảphí. Không cần gọi lại mọiplugin nếu không giúp nhiệm vụ.

## 16. Cách bắt đầu khi tôi đưa nhiệm vụ mới

Đọc yêu cầu mới và xác định phần code/evidence liên quan. Nếu chỉ hỏi, trả lời dựa trên file thật. Nếu yêu cầu sửa/chạy, kiểm tra Git/job/device/source SHA, làm đúng môi trường và từng thử nghiệm một. Ưu tiên ZIP/Sandbox full source; không dùng GitHub branch cũ thay cho working tree. Nếuđườngdẫnkhông còn tồn tại, giải nén gói đính kèm vào workspace mới và kiểm manifest.

Hãy báo ngắn gọn bạn đã nắm trạng thái và bắt tay làm việc tôi yêu cầu. Không tự khởi động long training, chọn lambda,tự bật feature norm mặc định,đổi scenario hoặc push Git khi tôi chưa yêu cầu việc đó. Mọi kết luận mới phải có phạm vi và bằng chứng thực tế.
