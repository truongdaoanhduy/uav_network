# V416 — tiếp tục đóng lỗi baseline từ V415

Ngày kiểm chứng: 14/12/2026. Nguồn đầu vào được kiểm tra trực tiếp là commit `0141dc2caeb9a32e0730bb505a4ff0a30ccc232b`, không phải bản V413 hoặc một ZIP kiểm toán cũ. Nhánh sửa: `fix/v416-baseline-remaining-defects-20261214`.

## Phạm vi đã chốt

MATD3/MASAC canonical, seed 44, actor 91D, 5 action liên tục (XY và HELLO/DATA/ACK học riêng), 8 action rời rạc. Công suất mỗi RF head trong 0,025–0,1 W; ACK của GCS 0.1 W. Giữ 6 UAV + GCS, bản đồ 1.000 m, 15 target, 10 building, 3 blackout, độ cao 100 m, dt 1 s, horizon<=1000. DS MAX raw-count, mf=me=.8, eta=0, thưởng AoI blackout 0. PHY giữ vị trí cố định trong từng tick 1 s. Giữ C3 strict, no-shield và preflight năng lượng đầy đủ.

Không đổi loss, actor, critic, lịch optimizer, reward khoa học hoặc mô hình sóng để làm test đạt. Test/chế độ lịch sử được giữ nhưng không phải baseline được hỗ trợ.

## Hai nguyên nhân gốc được sửa trong V416

| Mục | Sai trước sửa | Cách sửa và tác dụng | Bằng chứng |
|---|---|---|---|
| Full-session checkpoint áp dụng trạng thái trước khi kiểm tra đủ | Trọng số/optimizer/replay có thể đã được chép rồi mới phát hiện world sai schema/dtype, prior sai shape, cursor replay sai hoặc RNG hỏng. Giá trị best_eval không chuyển được sang số cũng gây lỗi sau khi đã ghi. Phiên bị từ chối nhưng trạng thái sống đã thay đổi. | Tách các validator chỉ đọc cho learner/optimizer/replay/world/prior/RNG/scalar; chạy toàn bộ trước lần copy đầu tiên. Giữ kiểm tra source SHA và hợp đồng thực nghiệm. | Test thật với adapter Warp 91D và cả 2 learner: cố tình làm trọng số lưu lệch +7, replay 777, battery 999; lỗi restore phải giữ nguyên mọi trọng số, replay 123, battery, RNG và update counter. RED 14/16 ca CPU ban đầu; thêm best_eval RED 2/2. Test model-shape vốn đã reject an toàn, không được đếm là lỗi mới. |
| CCA coalescing dùng giả định sóng của tick cũ | V415 bỏ qua các lần thăm dò kênh chắc chắn còn bận. Khi frame bắc qua biên tick, gain có thể đã đổi nhưng poll vẫn chờ deadline theo gain cũ. Probe tại 1,600000 s đáng lẽ kiểm tra ở 1,600003 s, lại chờ 1,600203 s. | Khi mở cửa sổ PHY mới, đưa busy poll về slot tiếp theo trên lịch gốc. Nếu vẫn bận, coalesce lại bằng các frame hiện tại. Giữ ngân sách 4.096 event budget và 16 site ABI wp.ref. | RED: ca gain về 0 thất bại trên CPU; ca gain giữ nguyên đạt. GREEN CPU/CUDA gồm lattice, backoff, event budget và ABI. Không đổi thành moving PHY. |

Giữ 91D bảo tồn ABI quan sát. Tuy nhiên full-session V415 có source SHA khác nên vẫn bị từ chối bởi chế độ exact resume; không xóa guard để gọi một phiên đổi source là bit-exact. Các phiên V416 và checkpoint V416 mới đã được chạy/resume thực.

Full-checkpoint preflight ngăn các lỗi kiểm định logic đã nêu trước khi ghi. Nó không phải cơ chế rollback cho lỗi phần cứng hoặc OOM xảy ra trong quá trình copy sau kiểm định. Phần kiểm tra shape/dtype của world được chuyển sang module riêng; test chống đọc dtype bằng D2H cũng được cập nhật để kiểm tra đúng validator mới. Các thông báo lỗi có tên field được bảo tồn.

## Kiểm chứng của đúng source V416

| Kiểm tra | Kết quả cuối |
|---|---|
| Hồi quy baseline CPU | 641 PASS, 121 SKIP CUDA, 0 failure/error; 762 case /151 file |
| Hồi quy baseline RTX3060 | 760 PASS, 2 SKIP theo môi trường, 0 failure/error; 762 case /151 file |
| MATD3 1024 world/replay1M/batch2048 | 24 bước ngoài,24.576 transition,40 optimizer update, exit 0 |
| MASAC 1024 world/replay1M/batch2048 | 24 bước ngoài,24.576 transition,40 optimizer update, exit 0 |
| Source trên CPU và Vast | 701/701 file trong inventory runtime trùng SHA256; đây không phải bản sao đầy đủ mọi tài liệu lịch sử trên Vast |
| Compute Sanitizer | 2 ca CUDA CCA PASS; memcheck 0 errors; không suy ra mọi data race đều đã được chứng minh hết |

Ba test mới nằm trong manifest hồi quy đang dùng: `tests/active_baseline_v415.json` (tên manifest/runner được giữ để tương thích), tổng 151 file. Các test cấp phát lớn được chạy trong tiến trình riêng, không bị bỏ khỏi danh sách.

Test horizon chạy 2 world đến 1.000 tick, lưu/nạp world ở 999, kiểm tra reward/energy hữu hạn, overflow 0, hết horizon đúng lúc, world đã done không tiến clock/motion/radio, reset một world không làm sibling đã done thay đổi. Đây là kiểm chứng lifecycle; không phải phép đo policy đã hội tụ.

Hai bài 1.024 world dùng chính entrypoint sản xuất, replay yêu cầu 1.000.000 được làm tròn lên 1.024×977=1.000.448 slot, batch 2.048, UTD 2, horizon 1000. Chúng cấp phát replay và thực sự cập nhật learner; không chỉ chạy simulator. Không cần đổi allocator hoặc tăng ngân sách event để qua bài này.

Cả MATD3 và MASAC hoàn thành 1.024 bước ngoài, 8.192 transition và 1.008 optimizer update, horizon 1000, 8 world, batch 128, UTD 1. Cả hai lưu full-session, khởi tạo tiến trình mới, resume từ 1024 và hoàn thành 1056 (thêm 32 update), exit 0. Eval 2 world ×128 tick ở cuối: MATD3 return≈-31.673,coverage 0,PDR 82/82=100%; MASAC return≈-20.344,coverage≈0.333,PDR 144/161≈89.44%. Cả hai collision_rate=1.0 theo proxy rủi ro môi trường mỗi bước; chất lượng policy còn kém. Các số này không phải bằng chứng hội tụ hay bảo đảm không va chạm. Lượt kiểm tra exact learner resume ngắn 6 bước so với 3 + resume 3 vẫn nằm trong regression và đạt; lượt dài kiểm khả năng restore và tiếp tục thật, không thực hiện đối chứng trọng số long-run độc lập.

## Vì sao số “lỗi còn lại” trong các báo cáo trước lớn

Các báo cáo đầu vào trộn nhiều snapshot, nhánh tùy chọn, tiêu đề lỗi tổng hợp và bản ghi trùng liên miền. 245 bản ghi của 4 báo cáo không phải 245 nguyên nhân gốc. Có mục đã sửa trong V414/V415, có mục là lựa chọn khoa học (frozen PHY/eta=0), có mục chỉ xuất hiện khi bật chế độ đã bỏ hỗ trợ. Một lượt smoke 256 bước hoặc phân tích tĩnh không bao phủ biên checkpoint hỏng hay frame bắc qua tick; V416 thêm test cho chính những trường hợp này.

Ma trận `V416_ALL_245_AUDIT_RECORDS_SCOPED.{json,csv}` giữ nguyên kết luận gốc và thêm scope V416; không tự chuyển mọi OPEN/PARTIAL thành FIXED. Các log RED và những lượt chạy chưa đạt được giữ trong evidence, có nhãn rõ. Lượt full CPU bị dừng để đổi sang source cuối không phải kết quả kiểm chứng cuối. Lượt full đơn tiến trình sau đó bị SIGKILL (exit137); cgroup ghi oom_kill=1 và peak khoảng 4.48 GB trên máy 7.5 GiB RAM. Báo cáo đầy đủ được tạo lại bằng các nhóm 20 file chạy trong tiến trình riêng; không bỏ test nào vì kết quả đỏ.

## Còn gì chưa được gọi là “hết lỗi hoàn toàn”

Lượt full CPU đã chạy đủ 796 file / 4.744 nodeid thu thập, chia 40 nhóm, mọi nhóm có JUnit. XML có 4.744 testcase node: 4.112 PASS, 280 FAIL, 352 SKIP. Thuộc tính tổng JUnit tests=5.042 có tính thêm subtest lúc runtime; có 285 failure tag và 0 error; không phải toàn repository xanh. Có 280 testcase node chứa failure; không failure nào thuộc 151 file baseline. So với XML V415 kế thừa, có thêm 1 failure được kiểm tra lại trực tiếp trên commit 0141dc2: test_v384_remaining_wave1::test_v4_c04_global_event_budget_cannot_be_evaded_by_slicing cũng FAIL ở V415. Probe cả 2 source cho 26 event ở budget 30 (không overflow) và 1 event ở budget 1 (overflow): không có bằng chứng V416 làm mất giới hạn event. Giữ assertion lịch sử nguyên trạng và kèm log đối chứng.

Policy cho source mới/sửa đạt; Python thay đổi dài nhất 482 dòng. Full-tree policy còn 73 violation có từ trước: 72 file dài và 1 log nặng; giữ báo cáo nợ này, không gọi toàn repository đạt gate kiến trúc.

| Nhóm | Tình trạng và ảnh hưởng | Có cần chọn lại cho baseline này? |
|---|---|---|
| Historical tests, CPU/reference/DSDV, các API cũ | Giữ failure và nguyên nhân trong XML/CSV; không đổi assertion chỉ để xanh. Không phải lời cam kết các chế độ đó chạy đúng. | Không; đã chốt giữ lại nhưng ngừng hỗ trợ. |
| eta>0, AoI penalty>0, EWMA, mf!=me | Còn giới hạn timestamp từng sample, metric/công thức opt-in, một số fallback FP64. Baseline khóa các nhánh này tắt. | Không; bật chúng sẽ đổi DS/reward và cần đợt kiểm chứng riêng. |
| Moving PHY/92D/shield/multichannel | Chế độ phụ còn vấn đề riêng. Moving PHY tăng độ phân giải chuyển động nhưng tăng chi phí và đổi môi trường học;92D đổi input/checkpoint; shield thay action thực thi và động học trải nghiệm. | Không; giữ frozen1s/91D/no-shield/single-channel đã được chọn. |
| ACK sidecar theo nguồn UavNetSim | Nguồn gửi PHY ACK trực tiếp sau SIFS ngoài request CSMA. Chưa đủ trace để đóng mọi câu hỏi half-duplex; không áp dụng đề xuất đổi MAC khi chưa chứng minh sai so với nguồn. | Không tự đổi trong đợt sửa baseline; nếu đổi mô hình này phải so sánh trace/PDR/energy riêng. |
| Timestamp first crossing khi bật thưởng delay | GCS có thể ghi đè trigger trong cùng tick; r_tp=w_aoi=0 của baseline nên nhánh thưởng này không hoạt động. | Không; không tự bật thưởng delay. |
| Hiệu năng/khả năng mở rộng ngoài miền hỗ trợ | Còn sync kiểm tra transition và công việc obs/reset. Clock/RNG hữu hạn; không tuyên bố mọi horizon/topology đều hợp lệ. | Không; test đúng miền6 UAV/400cell/horizon 1000. |
| T4 và mọi GPU/toolchain khác | Đã chạy GPU thật RTX3060 sm86 với requirements gốc. Không có bằng chứng runtime sm75 trong phiên này. | Không cần thuê thêm để sửa lỗi đã tái hiện; không gọi kết quả3060 là chứng minh T4. |
| Chất lượng policy | Lượt ngắn/dài kiểm lỗi runtime và đường học; risk/va chạm vẫn có thể cao khi policy chưa học đủ, đặc biệt với no-shield. | Không tự thay model để giảm số risk; cần thực nghiệm hội tụ riêng trước kết luận khoa học. |

Không có quyết định khoa học mới nào đang chặn hai bản sửa phần mềm ở trên. Giữ nguyên lựa chọn đã chốt là đủ để dùng baseline đã kiểm chứng; không phải tất cả mode trong repository đều đã được sửa.

## Môi trường và giới hạn bằng chứng

CPU thực chạy trên Sandbox Python 3.13.2, Torch 2.7.1+cu126 nhưng cuda_available=False, Warp 1.18.0. Đây là venv đã có của phiên trước, không phải một lần cài mới requirements/cpu.txt. GPU thực dùng Python 3.12.3, Torch 2.7.1+cu118, Warp 1.18.0+cu12 theo requirements gốc trên RTX 3060 12 GB; log phiên bản được kèm trong evidence. Hai runtime CUDA khác major trong wheel không tự chứng minh lỗi: đường chạy thực đã kiểm chứng trên cấu hình cụ thể này.

Mọi thay đổi của V416 là sửa code/test hoặc validator đã đọc trực tiếp; không cần đổi mô hình theo một paper khác cho hai lỗi này. Các báo cáo paper cũ vẫn được giữ để truy vết, không xem số lượng paper/agent là bằng chứng thay cho test. Không dùng subagent trong đợt tiếp tục này.

## Chạy lại

Cài `requirements.txt` trên Vast hoặc `requirements/cpu.txt` trong môi trường CPU riêng; xem `docs/INSTALL.md`. Từ root source:

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/run_baseline_regression_v415.py --junitxml=/tmp/v416_supported.xml
python scripts/maintenance/verify_source_manifests.py --check
```

Ví dụ cấu hình learner1024world đã chạy (đổi `--algo masac` để thử thuật toán còn lại):

```bash
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 \
  --mode single_gpu --device cuda:0 --seed 44 --num-envs 1024 \
  --replay-capacity 1000000 --batch-size 2048 --utd 2 \
  --outer-steps 24 --warmup-outer-steps 4 --horizon 1000 \
  --obs-dim 91 --cont-dim 5 --disc-dim 8 \
  --eval-envs 0 --eval-interval 0 --log-interval 4
```

ZIP có full source Git-tracked và submodule UavNetSim đúng pin, test, patch so với0141dc2, source manifests, ma trận và log. Không đưa venv/cache/token/model weights vào source. Bản source làm việc vẫn ở thư mục riêng Documents/NCKH; không ghi đè `uav_network` V413, không push/merge GitHub trong đợt này.
