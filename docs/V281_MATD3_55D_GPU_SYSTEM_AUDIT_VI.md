# V281 — Kiểm toán V280 Zhang-local55, GPU, MATD3, tanh và tính hợp lý khoa học

**Ngày:** 2026-12-06 (Asia/Ho_Chi_Minh).
**Repository:** https://github.com/truongdaoanhduy/uav_network
**Nhánh thí nghiệm:** `experiment/v281-v280-gpu-tanh-audit-20261206` (V280 nền `2763027`).
**Mã chính thức cho thí nghiệm:** `scripts/gpu/run_v280_zhang_local_ds55.py`.
**Script đo không sửa thuật toán:** `scripts/audits/v281_matd3_saturation_gpu_audit.py`.
**Môi trường Vast:** RTX 3060 12 GiB, 1 GPU, Python 3.12.16; cài từ `requirements.txt` vào `/workspace/.venv-v280-audit` thành công, PyTorch `2.7.1+cu118`, Warp `1.18.0+cu12`, NumPy `2.2.6`. Source ở `/workspace/uav_v280_audit`; `requirements.txt` gốc không sửa.

## A. Kết luận có bằng chứng

1. **Giảm Actor 353D -> 55D KHÔNG chữa tanh saturation.** MATD3 vanilla FP32, seed44, cùng kịch bản, E32, 140 vector steps, U4, batch128, replay4096 compact FP32: **532 optimizer updates**. GPU55 đạt 100% phần tử `|tanh(z)| > .99` từ lần đầu ở update225; ở update525 lại 100%, `mean |z|=7.0403`, trung bình `1 - tanh(z)^2 = 0.0002056`. GPU353 đã đạt 100% ở update150; update525 vẫn 100%, `mean |z|=8.061`. Hai mức bão hòa không nhất thiết diễn ra đơn điệu (GPU55 có đoạn sụt tạm thời ở update375–500). Không đủ cơ sở bảo 55D tốt hơn 353D chỉ nhờ bão hòa muộn.
2. **Actor gần như không phụ thuộc observation.** Re-run GPU55 sau khi thêm signed-action diagnostics, seed44, 532 updates: ở update525, toàn bộ 12 giá trị action XY thuộc vùng `|a|>.99`, và `max(std(a_x),std(a_y))` trong từng agent trên minibatch chỉ **0.0008516**. Signed mean XY của 6 agents lần lượt xấp xỉ `[(+1,-1),(-1,+1),(+1,-1),(-1,+1),(-1,+1),(+1,-1)]`. Hướng có thể thay đổi theo giai đoạn train, nhưng ở mỗi snapshot policy hầu như trả cùng hướng bất kể đầu vào; đây là bằng chứng policy collapse trong run ngắn.
3. **Không phải do DS input hoàn toàn hằng số.** Re-run cùng minibatch update525: khoảng **62%** agent-samples có native-cell `m(F)>0`; chỉ **4.2%** có `m(U)=1`. Dù vậy action vẫn gần như hằng. Do đó không thể đơn giản quy kết cho input DS toàn zero, và chưa chứng minh root cause duy nhất. `||dQ_0/da_0||` tại u525 ≈ **0.32135** không bằng 0; `tanh'(z)` gần0 là nút thắt truyền gradient khả dĩ. Muốn chứng minh quan hệ nhân quả cần critic-frozen / reward-zero / optimizer ablation, không chỉ quan sát đồ thị.
4. **Mô phỏng 55D chạy trên GPU thực:** E8×8steps 7 updates exit0; MATD3 GPU55/353 E32×140steps 532 updates, `integration_pass=true`, `safety_gate_pass=true`. Smoke E1024 + R524288 FP32 trên **cùng một RTX3060 12GB** qua 6 vector steps, 12 updates, batch2048, `replay_allocated_bytes=841261056` (0.78349 GiB); `nvidia-smi` max sampled **1725 MiB tổng VRAM** trong run. Đây chỉ là short-run memory fit, không phải kiểm thử 20k episodes/Kaggle T4.
5. **Full-horizon môi trường hoạt động** trong E8×1000steps, bằng `uniform random XY` và **không updates**: 8/8 episodes kết thúc do horizon, `safety_failed=0`, 33 cảnh báo braking margin, có **1 false-confirmed cell** trong 8 worlds; GCS target delivery mean **26.875%**, UAV area coverage **25.625%**, GCS delivered coverage **23.59375%**, battery end mean **27.415%**, `full40_success=0/8`. Đây là stress test chuỗi vật lý/DS/MAC/GCS, KHÔNG phải hiệu suất MATD3.
6. **Early trained policy held-out 8 episodes** (MATD3 GPU55 532 updates, train seed44, eval seed55, 1000 steps, deterministic): GCS delivery mean **9.0625%**, UAV coverage **10.34375%**, episode return mean **-272.044**, battery end **18.0887%**, false-confirmed **0**, `full40_success=0/8`, safety failures=0. Không đủ cơ sở khẳng định thất bại sau huấn luyện 20k; chỉ cho thấy hậu quả ở checkpoint sớm.
7. **Random XY đối chứng cùng seed55**, E8×1000steps, không cập nhật gradient, `uniform_warmup_transitions=8000`: GCS delivery mean **30.625%**, UAV coverage **24.50%**, return mean **+375.520**, full40 success0/8, false confirmation0. Checkpoint MATD3 early chỉ delivery9.0625%, coverage10.34375%, return−272.044 với **cùng seed khởi tạo môi trường**. Đây là bằng chứng early collapse ảnh hưởng hiệu quả, nhưng số episode nhỏ và policy-trained vs random có cơ chế stochastic khác; không gọi là chứng minh MATD3 kém random sau khi học đủ. Dữ liệu random seed55 đã lưu `gpu55_random_seed55_e8_h1000.json`.

## B. Các thành phần V280, phân biệt map và observation

- **Mô phỏng / DS:** map 20×20=400 ô, mỗi ô 50m; UAV6, target40, building20 cao110m hình hộp, blackout7, UAV cao50m, FoV half-angle45° => bán kính ground50m, horizon1000; `Pd=.90`, `Pf=.10`, DS unknown ban đầu1, evidence `raw_u16_count`, `ds_aoi_eta=0`, confirmation tại GCS `m(F)≥.90` và `m(U)≤.20`.
- **Actor 55D:** 14 telemetry (đã có x/y) + `[m(F),m(U)]` tại đúng ô native `(floor(x/50),floor(y/50))` trên ledger **của UAV nhận**, + 35 HELLO features từ gói mạng đã nhận + 1 GCS distance + 3 network route masks. KHÔNG đọc truth/DS GCS/ô lân cận. Test native-cell F/U bằng CPU DS reference, neighbor-in-same-pooling-block và GCS-ledger isolation PASS. **GPU CUDA xác minh tương đương**: các giá trị khi không có evidence và chỉ thay đổi ô lân cận/GCS đều `[0,1]`; khi chèn 2 evidence dương và 1 âm vào đúng ô, Warp tính F=0.8275862336, U=0.03448275849, khớp CPU reference F=0.8275862069, U=0.03448275862. Bộ tự kiểm `tests/test_v281_native_fu_cuda_provenance.py` chạy cả CUDA stream mặc định và stream riêng, Vast 8/8 tests PASS (gồm instrumentation tests). Critic joint-observation 6×55=330 cộng 6×2 actions=**342 inputs**.
- **Bản đồ DS 20×20 đầy đủ vẫn được bảo toàn** trong world/ledger để sense, fusion, reward, gửi evidence về GCS; không bị nén trong core DS. Kernel raw observation vẫn tạo 549D, gồm 5 channel pooling 10×10; adapter loại chúng khỏi actor55. Vì thế giảm replay VRAM là thật, nhưng **không đồng nghĩa giảm toàn bộ chi phí Warp observation kernels**.
- **Learned action:** chỉ 2D XY, không học TX power/routing. GCS/SILENT/PEER decision được chọn bởi heuristic event-driven từ local masks. `enable_peer_dissemination=false`, `enable_data_mule_forwarding=false`, song tuyến DATA tới GCS có thể đi qua HELLO distance-vector next-hop; không được mô tả sai rằng GCS routing luôn một-hop.
- **Safety Shield:** dùng vị trí/building thật của simulator để cưỡng chế an toàn; đây không phải oracle đưa vào Actor. Trong paper phải công bố external safety shield và không gộp hiệu quả của nó thành năng lực Actor tự học tránh building.
- **Thuật toán:** canonical continuous MATD3, ReLU `[256,256]`, default init, Adam lr3e−4, gamma.99, tau.005, policy_delay2, smoothing sigma.2, exploration sigma.1, FP32. Không LayerNorm/BatchNorm hoặc pre-tanh regularization trong baseline vanilla. Script V281 chỉ **đo sau update**, KHÔNG thay optimizer, reward hoặc network.

## C. Phân loại reviewer findings, severity và tình trạng

| Mức | Vấn đề / lập luận | Trạng thái |
|---|---|---|
| **P0 — hiệu quả học** | MATD3 55D lên đến 100% tanh saturation, gần như constant heading từng agent. Gradient Actor suy yếu và mission policy ở checkpoint sớm rất yếu | **ĐÃ TÁI HIỆN trên GPU**; chưa có giải pháp được chứng minh |
| **P1 — biểu diễn Dec-POMDP** | Actor chỉ thấy DS của ô hiện tại, không thấy memory ô khác (dù FoV quan sát ô khác). Có thể quay lại vùng đã thăm. CPU trajectory 8env×6 UAV×40step: mỗi UAV có evidence trung bình 15.729 cells nhưng 12.5% observations ở current cell có `(F=0,U=1)` dù evidence tồn tại nơi khác | **Hạn chế thông tin được đo**, không phải runtime bug; phải ghi đúng ablation Zhang-inspired, không gọi full Zhang parity |
| **P1 — chất lượng khoa học** | Không được khẳng định 55D giải quyết saturation, không được kết luận thuật toán hội tụ/mission success sau 140/1000 steps hoặc 532 updates | **Chưa chứng minh**; cần full20k episodes và nhiều seeds |
| **P1 — action semantics** | MATD3 học XY, network communication heuristic; không được viết Actor RL cùng tối ưu TX/routing nếu chưa huấn luyện các head đó | **Thiết kế hiện hữu**, cần mô tả đúng |
| **P1 — network physics** | No peer dissemination không có nghĩa tắt toàn bộ peer relay route; GCS DATA có next-hop HELLO_DV. Cần phân biệt forward GCS vs exchange peer evidence, xác minh thực nghiệm relay throughput nếu claim multi-hop | **Cấu hình và source đã kiểm tra**, throughput-by-hop chưa đo |
| **P2 — compute cost** | World vẫn khởi tạo raw549 + `_observe_map_v79` 100 pooled cells×6UAV×E dù Actor55 bỏ các maps; có chi phí kernel không cần cho Actor55 | **ĐÃ TRUY VẾT**, chưa benchmark overhead/cắt bỏ kernel |
| **P2 — an toàn** | 33 cảnh báo braking margin trong random full horizon; 0 fatal safety failure, 0 pair/building/boundary collisions reported | **ĐÃ ĐO**; warnings nên được phân tích chứ không gọi là zero warnings |
| **P2 — false positive** | 1 false-confirmed cell/8 full-horizon random episodes, không phải 0; Pd.9/Pf.1 và threshold.9 không loại hoàn toàn false positive | **ĐÃ ĐO**; cần nhiều seeds để ước lượng FPR |
| **P2 — phần cứng** | E1024,R524288 FP32 đã fit RTX3060 12GiB ở 6 steps; chưa chứng minh peak lâu dài hoặc T4 | **Smoke GPU PASS**, long-run OOM chưa test |
| **P2 — kiểm thử lịch sử** | Test V85 `test_v85_files_parse_and_respect_500_line_policy` kiểm tra runner V81 dưới500 dòng; V81 đã514 dòng ngay trước V280 | **Lỗi policy lịch sử**, tách khỏi các test logic V281; không được nói full suite toàn pass |

## D. Có ảnh hưởng cấu hình, truyền thông, sensor, logic so với V280 không?

**Không có thay đổi thuật toán, scenario YAML hoặc MAC/PHY/DS formula trong V281.** Đường học và heldout V280 đều encode local55. Verification cũ V280: unit torch↔NumPy parity, 55D slot contract, GCS/neighbor oracle non-leak, MATD3/MASAC CPU gradient update+heldout. V281 thêm module chẩn đoán riêng và test TDD; **Final Sandbox regression 94 passed, 8 skipped, 1 deselected**, phần bị loại là quy định V81 500 dòng đã lỗi trước V280; **Vast CUDA audit 8/8 passed** gồm CPU, CUDA default/non-default stream và các test instrumentation; ba lỗi quan sát trong quá trình thực hiện được phân loại: một lỗi tên đường dẫn test do command sai; một lỗi setup `learning_starts > replay_capacity` do phép thử; một lỗi **diagnostic** báo actor gradient cũ ở critic-only update đã được test đỏ→xanh và sửa (không liên quan kết quả loss hay optimization). Không có bằng chứng GPU test nào cho thấy V280 55D làm hỏng xác nhận target, map DS hoặc network; cũng không thể tuyên bố đã kiểm chứng mọi trường hợp hiếm.

## E. Kịch bản tái hiện và bằng chứng nguyên bản

Mã audit: `scripts/audits/v281_matd3_saturation_gpu_audit.py`. Chạy từ project root trên Vast có dependencies:

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/workspace/.venv-v280-audit/bin/python scripts/audits/v281_matd3_saturation_gpu_audit.py \
 --mode zhang_local55 --probe-every-updates 25 \
 --probe-output /workspace/v281_matd3_gpu55_seed44_recheck_probe.jsonl \
 --algorithm matd3 --allow-experimental-physics \
 --world-device cuda:0 --learner-device cuda:0 --envs 32 --steps 140 \
 --horizon 1000 --batch-size 128 --learning-starts 256 \
 --replay-backend cuda_compact_fp32 --replay-capacity 4096 \
 --updates-per-step 4 --log-interval 35 --seed 44 \
 --output /workspace/v281_matd3_gpu55_seed44_recheck_train.json
```

Thay `--mode ds_lean353` để chạy đối chứng 353D; không đổi YAML/action/MATD3 hyperparameters; mỗi mode bắt đầu từ khởi tạo riêng nhưng cùng seed. Các raw artifacts đã được chép nguyên byte từ Vast sang `docs/V281_GPU_EVIDENCE/`:

- `gpu55_s44_actor_probe.jsonl`: **22 records**, update 1,25,...,525, gồm pre-tanh, signed XY mean/std, local DS informativeness, ∇Q, gradient norm.
- `gpu353_s44_actor_probe.jsonl`: **22 records**, update 1,25,...,525, có signed XY mean/std (run trước khi thêm `actor_updated_this_step` và local-DS-only fields).
- `gpu55_s44_training_summary.json`, `gpu353_s44_training_summary.json`: mỗi mode 532 updates, 0 completed episode.
- `gpu55_e1024_r524288_memory_smoke.json`, `gpu_e1024_vram_samples.csv` (sampling không bắt được peak giữa hai lần poll).
- `gpu55_full_horizon_random_e8.json`: random no-update full horizon seed44, 8 completed episodes.
- `gpu55_s44_early_trained_heldout8.json`: trained MATD3 seed44, heldout deterministic seed55, 8 episodes×1000.
- `gpu55_random_seed55_e8_h1000.json`: uniform random XY seed55, 8 episodes×1000, không updates; đối chứng môi trường cùng seed55 với heldout early-trained MATD3.
- `MANIFEST.sha256`: checksum tất cả raw artifacts, kiểm lại từ thư mục evidence bằng `sha256sum -c MANIFEST.sha256`. **9/9 tệp đã được đối chiếu Vast→Sandbox khớp chính xác SHA-256**.

## F. Kết luận chưa thể thực hiện / hướng kiểm tra tiếp theo

- **KHÔNG** nói 55D chữa tanh; **KHÔNG** quảng cáo baseline này có learned routing/TX; **KHÔNG** báo DCDDPG gốc Zhang vì scenario và agent features/action khác.
- Với paper, thiết kế observation cần thí nghiệm khoa học 55D local DS vs 353D pooled-map DS (và nếu phù hợp CNN encoder 20×20), *giữ đồng nhất* envs, horizon, training episodes, action 2D, seed arrays, reward, Shield; tính **GCS Delivery**, **Discovery**, **Coverage**, return/IQM, false confirmation, safety và VRAM cùng phân phối action trên heldout đầy đủ.
- Để khắc phục collapse cần kiểm thử giả thuyết critic gradient/Adam/tanh bằng đối chứng nguyên nhân và logging ∇aQ, pre-tanh z, learned heading diversity. BatchNorm, LayerNorm, RMSNorm, output regularization chỉ nên xếp **modified-MATD3**, không tráo thành vanilla mà không ghi rõ.
- Thử full 20.000 episodes + ít nhất 3 seeds, validation riêng test. 532 updates, 140 vector steps, 8 episodic eval chỉ là pilot. Không có exhaustive formal proof no bugs; các hợp đồng đã test nằm ở các file liên quan `test_v280_zhang_local_ds55.py`, `test_v281_matd3_gpu_saturation_audit.py`, các test V264/V267–269/V275/V277–279.
