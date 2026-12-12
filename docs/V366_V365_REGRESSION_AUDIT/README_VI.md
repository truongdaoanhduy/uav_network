# V366 — Kiểm toán hồi quy end-to-end của tính năng tùy chọn V365

Ngày kiểm toán: **2026-12-09**. Đối tượng: V365 `222fe4eee17fd6641a3ab6b1c9d18f859a9ad3c4` trên nền V364 `60dcb24ca8b873bbdaf1135a25ca196ac6f50f88`. V366 là nhánh sửa **hai lỗi cục bộ** trong runner V365 và kiểm chứng tương thích, **không sửa mô phỏng PHY/MAC, DSDV/HELLO, nguồn DS MAX, MATD3 hoặc YAML scenario**.

## Phương pháp

1. Đọc và đối chiếu các đường code thực sự chạy: CLI V365 -> Params V336/V338 -> OneHopWorldV365 -> HELLO/DSDV -> injection/queue -> Warp PHY/MAC -> original-source ledger/ACK -> Zhang MAX reward -> HybridMATD3 update.
2. So sánh diff **GitHub** V364→V365, 9 file mới, không có thay đổi file production V364.
3. Chạy toàn bộ tập `tests`: `timeout 180s python -m pytest -q --tb=no tests` đến ~58% rồi dừng do thời gian, không được xem là PASS. Các failure đầu thuộc test historical; 8 test cụ thể được tái chạy trên V364 với kết quả FAIL giống nhau.
4. Chạy toàn bộ `tests/test_v33*.py` .. `tests/test_v36*.py`, tái chạy lỗi trên V364, các test liên quan V365/V366, so sánh 2 world với same seed/executed action, CPU stress 512 & 1024 world.
5. Dùng triage từ source pinned UavNetSim để phân biệt control-plane DSDV tự relay với chính sách V365 *application hop*, không tự nhận đây là full L3 RL routing.

## Lỗi thực sự đã sửa (RED → ROOT CAUSE → GREEN)

### BUG-1: script V365 không khởi động được nếu không tự set PYTHONPATH

**Tái hiện (RED)**, từ repository root:

```bash
env -u PYTHONPATH /home/aduy/miniconda3/bin/python scripts/gpu/train_one_hop_power_v365.py --help
# V365 trước sửa: ModuleNotFoundError: No module named 'scripts'
```

Trong khi `train_joint_radio_v345.py` chạy bình thường bằng cách gọi trên. **Root cause**: V365 runner mới quên bootstrap `ROOT` và `research/zhang_xue/src` vào `sys.path`, khác với runner V364 đã kiểm chứng; Python chỉ thêm thư mục file script (`scripts/gpu`) khi chạy trực tiếp.

**Fix**: thêm bootstrap dựa trên `Path(__file__)` vào runner V365 trước import internal modules. **Không sửa** code thế giới mạng, PHY, MAC, reward, learner. **GREEN**: test subprocess `test_v365_direct_cli_help_without_py_path_works_like_v364` PASS; gọi `--config` thật (2 env, 2 steps) không có `PYTHONPATH` vẫn sinh JSON kết quả. Cấu hình mặc định `enabled=false` tiếp tục từ chối chạy.

### BUG-2: các field mô tả routing/action ABI trong JSON bị bỏ qua mà không cảnh báo

**RED**: sửa `configs/v365_optional_hop_power.json` riêng thành `"routing_control_plane":"aodv_no_dsdv"` hoặc `"actor_action":"packet_level_route_and_channel_with_11dims"` rồi bật `enabled=true`. Hàm `load_pilot_config_v365` trước sửa **vẫn chấp nhận**, mặc dù **network vẫn là DSDV** và Actor vẫn là 95D với 4 continuous+8 receiver logits.

**Root cause**: loader chỉ kiểm tra power limits, HELLO interval và mode, nhưng không kiểm tra các trường công bố semantics đã biên dịch cứng. Đây là rủi ro **silent scientific configuration misrepresentation**, không phải implementation đã hỗ trợ AODV hay thay ABI.

**Fix**: fail-closed khi `routing_control_plane`, `actor_action`, hoặc `app_relay_semantics` không trùng giá trị runtime đã hiện thực. **GREEN**: 2 test `test_v365_config_rejects_claimed_*` PASS, config chính thức `enabled=true` giữ nguyên giá trị hợp lệ và chạy được.

## Kiểm tra không ảnh hưởng kịch bản và code baseline

- **88/88 trường `GPUWorldV80Params` giống nhau** giữa `make_radio_energy_world_v345()` (V364) và `make_one_hop_world_v365()` khi truyền cùng 5 tham số public factory.
- **170/170 mảng `network.data`** có cùng tên và shape. Không đổi cấu trúc record/ledger/queue của `state_v67`.
- Hai world 4 env×10 tick, seed44, actions công suất giống nhau, `SILENT` hoặc chọn **GCS trực tiếp**: các array kiểm thử của routing, MAC ACK/retry, stats GCS/peer, ledger, power/energy, battery, reward, world positions đều **byte/element identical**. V366 cũng bổ sung test tự động 2 env×4 bước.
- `scripts/audit/verify_gate_locks_v349.py`: G01–G11 đã khóa, SHA không bị thay. `verify_fullflow_attestations_v353.py`: G01–G11 `PASS_FULLFLOW_CPU`; **G12 vẫn PENDING**.
- Existing V365 test gồm real HELLO decoded, route_dist==1, không đọc oracle PHY gain, GCS/peer deliver, original-source DS provenance, forced DSDV next-hop change phải fail-closed, fixed 100mW control, HybridMATD3 replay loss finite. V366 thêm subprocess import/config và đối chiếu full config/state/baseline.

## Cách phân loại các test historical bị đỏ

- `python -m pytest -q --maxfail=8 tests`: **260 PASS, 12 SKIP, 8 FAIL** trước khi dừng. Tái chạy **đúng 8 test** trên worktree V364 tại commit `60dcb24`: **vẫn 8 FAIL**, nên không phải do thêm V365.
- Các test cũ kiểm SHA V136, số file thuật toán thời V122–V132 (`30` trong khi hiện `43`), độ dài runner cũ `<=500` ở thời V138, và vị trí khai báo kernel MAC cũ. Chúng là test version-freeze lịch sử, không được âm thầm sửa để màu xanh.
- Chạy nhóm thời V33x–V36x từ V365 trước sửa: **433 PASS, 1 SKIP, 1 FAIL**. Failure `tests/test_v359_g10_gate_lock.py::test_g10_fingerprint_is_not_accidental_g09_replacement` yêu cầu **G11 PENDING**, trong khi V364 đã khóa G11; chạy lại riêng test này trên **V364** cũng FAIL, nên là outdated gate expectation. Một lần kiểm định hiện đại có thể `--deselect` chính xác test lịch sử đó, nhưng phải nêu rõ đã loại trừ một test, không gọi đó là toàn bộ test suite PASS.
- Toàn bộ `tests` với timeout 180 giây đi đến **~58%** rồi exit124, nên **không có kết luận** toàn bộ 436 file test đã chạy xong. Không đổi G01–G11 hay test lịch sử để qua gate.

## Stress-test production-adjacent, sau khi fix

Dưới đây đều là **Warp CPU thật** (không synthetic packet), `seed=44`, `power_mode=learned_both`, `updates_per_step=4`, dùng config mission gốc + V365 opt-in. Đây là **pilot ngắn** nhằm bắt lỗi, **không phải training 20k episodes**.

| Pilot | Batch | Replay transitions tạo | MATD3 optimizer updates | GCS DATA | Peer DATA | GCS Zhang MAX gain | Peer MAX gain | Mean HELLO W | Mean DATA W | MAC overflow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 env × 12 ticks | 1024 | 6144 | 40 | 2353 | 20999 | 62209 | 246290 | 0.2655 | 0.2668 | 0 |
| 1024 env × 4 ticks | 2048 | 4096 | 8 | 1932 | 13457 | 25875 | 91675 | 0.2605 | 0.2630 | 0 |

JSON kết quả có reward, năng lượng radio, MAC retries, chi tiết benchmark và SHA-256 của 4 nguồn gồm runner/onehop/model/PHY-MAC. **Bốn JSON trong `docs/V365_OPTIONAL_LEARNED_HOP_POWER` là bằng chứng của commit V365 gốc**, SHAs phản ánh đúng source V365 trước khi sửa bootstrap loader. Chúng vẫn được giữ nguyên; bằng chứng V366 mới nằm trong thư mục này, không ngụy tạo lịch sử.

## Giới hạn còn lại/không đánh tráo khái niệm

- DSDV **vẫn hoạt động** cho discovery/HELLO và control; V365 là action chọn **đích nhận DATA một hop ở tầng ứng dụng**, sau đó peer chọn hành động mới ở tick tiếp theo. Không tự động biến thành per-packet RL L3 router như MAQMIX.
- V365 guard dùng `q_visited` để ngăn DSDV chèn hop trung gian không chọn. Legacy `stats_loop` khi opt-in có thể đếm cả **blocked relay** chứ không chỉ topology loop; thống kê này không nên đưa nguyên xi làm loop KPI. Chưa thêm counter phân loại mới để tránh thay đổi core V364.
- Hiện chưa có GPU CUDA: `torch.cuda.is_available()==False`. **Không** kiểm chứng CPU↔GPU packet parity, benchmark 20k episodes, throughput tối đa, hoặc tính hội tụ/khả năng thắng baseline; các phần đó cần GPU và đánh giá đa seed dài hạn.
- `fixed_100mw` dùng chỉ để evaluate (`updates_per_step=0`). So sánh KPI với learned cần cùng số env, seed, policy và lượng steps — các pilot ở đây không nhằm công bố cải thiện khoa học.
- Ổ `/home` còn khoảng 2.2 GB trống trong quá trình kiểm toán; không tạo checkpoint, archive hay video nặng; không thuê GPU.

## Cách chạy kiểm tra

```bash
# Từ repository root, từ V366 không còn cần export PYTHONPATH cho CLI:
python scripts/gpu/train_one_hop_power_v365.py --help

# Những tests mới:
PYTHONPATH=research/zhang_xue/src:. python -m pytest -q \
    tests/test_v365_optional_one_hop_power.py \
    tests/test_v366_v365_integration_audit.py

# Source freeze / attestations:
python scripts/audit/verify_gate_locks_v349.py
python scripts/audit/verify_fullflow_attestations_v353.py

# Chạy nhóm gần đây và chỉ loại đúng test V359 có bằng chứng đã FAIL trên V364:
PYTHONPATH=research/zhang_xue/src:. python -m pytest -q \
    tests/test_v33*.py tests/test_v34*.py tests/test_v35*.py tests/test_v36*.py \
    --deselect tests/test_v359_g10_gate_lock.py::test_g10_fingerprint_is_not_accidental_g09_replacement
```

### Kết quả kiểm tra hồi quy hiện đại cuối cùng (sau sửa)

`tests/test_v33*.py` đến `tests/test_v36*.py`, bao gồm test V365 gốc và V366 mới: **436 PASS, 1 SKIP, 1 DESELECTED**, exit code **0** trong 32.43 giây. `DESELECTED` là duy nhất `test_v359_g10_gate_lock.py::test_g10_fingerprint_is_not_accidental_g09_replacement`, đã chạy riêng với kết quả FAIL trên V364. Kết quả này **không** có nghĩa `pytest tests` toàn bộ repository đã PASS (bộ toàn repository có historical failures và hết giới hạn thời gian ở ~58%).
