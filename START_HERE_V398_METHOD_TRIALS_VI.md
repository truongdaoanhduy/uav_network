# V398 — thử từng cách chống bão hòa MATD3

Ngày 12/12/2026, Asia/Ho_Chi_Minh. Gói này tiếp nối đầy đủ V396/V397. Các phương pháp mới được thử riêng trong harness audit; mặc định learner vẫn giữ nguyên. Đây không phải tuyên bố mọi lỗi cũ đã được sửa hoặc policy đã hội tụ.

V398 có **47 lượt learner**: 34 replay CPU, 6 stress CUDA 10000 updates, 4 online CPU và 3 online CUDA learner + CPU World (có một lượt baseline lặp cùng seed). Fast với cận `||w||+|b|≤2,5` giữ sat99=0 ở mọi mốc stress đã ghi; baseline Fast GPU cuối 51,4648%, head decay 0,01 còn 47,2412%, cận chỉ weight còn 0,008138%. Cận logit này cần feature norm ≤1; không áp dụng nguyên xi cho Canonical MLP không chuẩn hóa feature. Kết quả online chưa chứng minh lợi ích nhiệm vụ; cùng seed GPU còn có dao động lớn khi lặp baseline.

## Đọc kết quả

- [Báo cáo chính V398](docs/v398_method_trials/BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md).
- [Tất cả bảng kết quả và link raw JSON](docs/v398_method_trials/RESULT_TABLES_V398.md).
- [CSV V398](audit/v398_method_trials/EXPERIMENTS_V398.csv) và [JSON V398](audit/v398_method_trials/EXPERIMENTS_V398.json).
- [Đối chiếu các khẳng định toán học trong đề xuất](docs/v398_method_trials/CLAIM_CHECK_V398_VI.md).
- [Báo cáo V397: BatchNorm, nguyên nhân, lỗi đã sửa và chưa sửa](docs/v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md).
- [Trạng thái CUDA World và năm lần thử thất bại](docs/v397_root_cause/GPU_WORLD_STATUS_V397.md).
- [Đối chiếu baseline online lặp cùng seed](audit/v398_method_trials/GPU_ONLINE_REPEATABILITY_V398.json).
- [Review độc lập vòng đầu](docs/v398_method_trials/INDEPENDENT_REVIEW_V398_ROUND1.md) và [bản sửa thiếu provenance probe](docs/v398_method_trials/REVIEW_FIX_V398_VI.md).
- [Kết luận review sau sửa](docs/v398_method_trials/INDEPENDENT_REVIEW_V398.md): P2 đã đóng, không còn finding đáng kể trong phạm vi 51 file code/config được review; các giới hạn khoa học và lỗi legacy vẫn được giữ.
- [Đồ thị stress GPU](docs/v398_method_trials/V398_GPU_STRESS.png) và [đồ thị online](docs/v398_method_trials/V398_ONLINE_OUTCOMES.png).

Mỗi thí nghiệm có `.json`, `.log`, `_RECEIPT.json`. Receipt giữ nguyên lệnh, interpreter, giờ UTC, mã thoát và SHA256. Các timestamp UTC không phải giờ Việt Nam.

## Chạy lại một phương pháp

Chạy tại thư mục gốc sau khi giải nén. Dùng environment phù hợp: [CPU requirements](requirements/cpu.txt) hoặc [Clore CUDA 12.6 requirements](requirements/clore-cu126.txt). `requirements.txt` gốc là profile Vast/cu118 lịch sử, không dùng để ghi đè environment Clore đã kiểm chứng.

```bash
python -m pip install -r requirements/cpu.txt
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=.:research/zhang_xue/src python -m audit.v398_method_trials.run_logged --case fast_head_bound25 --dataset audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz --device cpu --updates 1000 --every 100 --prefix runs/v398_cpu_fast_bound_new --budget-s 1200
```

Đổi `--case` để thử một trường hợp khác; danh sách đầy đủ ở [CASES trong methods.py](audit/v398_method_trials/methods.py). Ví dụ: `canonical_baseline`, `canonical_sop`, `canonical_soft25`, `canonical_ig`, `canonical_tier1`, `fast_baseline`, `fast_head_row25`, `fast_head_bound25`, `fast_bundle`. Mỗi lần chỉ chạy một lệnh. Prefix đã tồn tại sẽ bị từ chối để giữ bằng chứng.

World thật trên CPU:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=.:research/zhang_xue/src python -m audit.v398_method_trials.run_online_logged --case fast_head_bound25 --device cpu --world-device cpu --outer-steps 1032 --prefix runs/v398_online_fast_bound_new --budget-s 1200
```

1032 outer steps gồm 32 bước random warmup và 1000 critic updates, 8 World song song trong cùng một thí nghiệm; đây không phải chạy nhiều cấu hình cùng lúc. Mỗi policy được đánh giá trên 4 World, horizon 128 và tail SILENT 12 bước.

GPU learner trên Clore sau khi CPU hoàn tất:

```bash
python -m pip install -r requirements/clore-cu126.txt
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=.:research/zhang_xue/src python -m audit.v398_method_trials.run_logged --case fast_head_bound25 --dataset audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz --device cuda:0 --updates 10000 --every 1000 --prefix runs/v398_gpu_fast_bound_new --budget-s 1800
```

Với đúng Clore Celeron G3900 thiếu AVX đã dùng trong phiên này, online CPU World + CUDA learner còn cần `--experimental-cpu-no-avx --warp-cache-dir /workspace/v396-cpu-noavx-attribute-cache`. Đây là nhánh thực nghiệm cho host đó. Không dùng flag này như cách sửa chung cho mọi CPU; không đổi thành `--world-device cuda:0` rồi coi các kết quả ở đây là bằng chứng chạy full CUDA World.

## Code nào đã thay đổi?

Phần V398 gồm adapter từng phương pháp, runner offline/online, telemetry Jacobian, test CPU/CUDA, bộ lập bảng và kiểm tra provenance. [methods.py](audit/v398_method_trials/methods.py) giữ code thử riêng; [run_one.py](audit/v398_method_trials/run_one.py) chạy replay; [run_online.py](audit/v398_method_trials/run_online.py) dùng production World/train/eval loop.

Trial cố ý từ chối `save/load` checkpoint production vì kiến trúc/normalizer có thể khác. Gói này chứa full source và kết quả; không chứa một checkpoint đã được chứng minh hội tụ. Nhánh production có pre-tanh L2 từ V396 vẫn hỗ trợ checkpoint theo cấu hình của nó. Các sửa lỗi RF/mask/ledger thực tế ở V397 được giữ đầy đủ.

Không bật AMP/TF32. Telemetry có chuyển số ra host tại mốc đo; không tuyên bố harness zero-sync. Mặc định `actor_feature_norm=False`, `pre_tanh_l2_weight=0` được giữ.
