# Bắt đầu với V399R1 — full code và log kiểm chứng CPU

Đọc `reports/BAO_CAO_KIEM_CHUNG_V399R1_VI.md` trước khi dùng các kết luận V399 cũ. Bản sửa giữ 11 báo cáo gốc để đối chiếu, nhưng không kế thừa nhãn toàn bộ PASS/hội tụ/CUDA World từ các báo cáo đó.

**Gate toàn repository cuối, lượt 89: vẫn FAIL.** Dòng tổng kết pytest ghi **179 failed, 3.821 passed, 255 skipped, 8 warnings và 266 subtests passed**. Phân tích JUnit tách được **174 testcase identities còn lỗi, chứa 179 failure elements**. JUnit có 4.247 testcase elements: 3.818 PASS, 255 SKIP và 174 FAIL. Số PASS của CLI và JUnit khác cách biểu diễn subtests; không cộng hoặc hoán đổi hai hệ đếm này.

So với 259 testcase từng lỗi ở V397, **86 hiện PASS, 173 còn FAIL**. So với 264 testcase lỗi ở lượt toàn repo đầu tiên của lần kiểm chứng này (lượt 20), **91 hiện PASS, 173 còn FAIL**. Lượt cuối phát sinh thêm một identity lỗi attestation: test full-flow đã thay đổi nên chứng nhận hash cũ không còn khớp. Không chỉnh hash attestation để che sai khác này.

Receipt và log quyết định: `evidence/89_FINAL_FULL_REPOSITORY_CPU_INVENTORY_RECEIPT.json`, `evidence/89_FINAL_FULL_REPOSITORY_CPU_INVENTORY.log`; bảng phân tích ở `evidence/89_INVENTORY_ANALYSIS/` và matrix cuối ở `evidence/FINAL_FAILURE_MATRIX_V2/`. Lượt 89 kết thúc exit code 1, không timeout. Source hash trong phạm vi runner v3: `38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448`; SHA256 log: `3e1286208a26bb57209c31a3bdf7d6125c536bc8cfd3dba06dba3ea6446d6118`.

Kết quả CPU hỗ trợ các sửa cụ thể dưới đây. **Chưa có full CUDA World smoke, chưa xác định chắc nguyên nhân lệch online cùng seed trên GPU, chưa chứng minh cải thiện chất lượng nhiệm vụ UAV hoặc hội tụ.**

## Cấu trúc

- `source/`: full source V398 + patch V399 + sửa tiếp V399R1. Đường code trong báo cáo tính từ đây.
- `inputs/`: ZIP bàn giao V398 nguyên bản (bên trong có ZIP nguồn hash2a26…), ZIP V399 nguyên bản, hai PDF và replay NPZ512 transitions dùng trong lượt mới.
- `evidence/`: các log thất bại và thành công, XML, receipts, config/seed, stress traces, schedule, checkpoint verification.
- `reports/`: báo cáo kết luận, matrix từng failure identity, diff/source manifests, provenance và review chỉ đọc.
- `tools/`: runner ghi evidence và các helper tái lập; có cả probe cũ sai đã được giữ để giải thích log.
- `REVISION_METADATA_V399R1.json`, `PACKAGE_CONTENTS_SHA256.json`: định danh bản sửa và hash từng file của gói.

Không giải nén đè lên cây lịch sử. Trên Sandbox, source đã chuẩn bị nằm tại:
`/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/source`.
Python CPU đã cài cho cây này:
`/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python`.

## 1. Nếu dùng chính cây Sandbox đã kiểm

```bash
cd /home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/source
V399_CPU_PY=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python
"$V399_CPU_PY" -m pip check
```

Không cài lại vào global hoặc môi trường cũ chứa `.venv` của dự án khác. Torch của venv này là CPU-only. GPU trên Clore là bước sau, chưa được kiểm trong gói này.

## 2. Nếu dùng bản ZIP ở một thư mục mới

Giải nén vào thư mục mới, đặt terminal tại gốc gói chứa `source/` và `tools/`.

```bash
python3.12 -m venv venv_cpu
V399_PACKAGE_ROOT="$PWD"
V399_CPU_PY="$V399_PACKAGE_ROOT/venv_cpu/bin/python"
cd source
"$V399_CPU_PY" -m pip install -r requirements/cpu.txt
"$V399_CPU_PY" -m pip install -r requirements/cpu-audit-extras.txt
"$V399_CPU_PY" -m pip check
cd "$V399_PACKAGE_ROOT"
```

Profile pin nằm trong source; `evidence/72_FINAL_CPU_ENVIRONMENT/pip_freeze.log` là toàn bộ môi trường thực tế đã kiểm. Các đường editable trong freeze ghi cây Sandbox nên không dùng nguyên file freeze đó để cài vào máy khác.

### Phục hồi prerequisite UavNetSim cho các source-provenance tests

Portable source chứa code vendored của V398. Một số test đòi checkout Git thật và các ảnh/assets upstream đã bị loại khỏi ZIP nguồn cũ. Dùng helper dưới đây để lấy đúng commit công khai và chỉ bổ sung tệp thiếu. Nó dừng nếu code hiện có khác source upstream; không ghi đè code hiện có và không tạo commit lịch sử giả.

```bash
python3 tools/restore_upstream_checkout.py \
  --source-root source \
  --receipt reruns/UPSTREAM_BOOTSTRAP.json
```

Commit: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, repository `https://github.com/Zihao-Felix-Zhou/UavNetSim.git`. Cây Sandbox đã phục hồi prerequisite này. Nếu bỏ qua bước trên ở bản ZIP mới, nhóm test provenance có thể fail thêm vì metadata/assets thiếu; đó là khác biệt môi trường đã nêu, không phải full-suite result89 đã được tái lập.

**Kiểm helper:** lượt 88 thất bại vì mirror chỉ có FETCH_HEAD nên clone không mang theo commit đã pin. Bản helper cũ và log thất bại được giữ. Helper hiện tại fetch explicit commit từ origin, kể cả khi dùng local mirror; lượt 90 PASS trên một bản vendored mới, xác minh 161 non-pyc blobs và bổ sung đúng 25 tệp thiếu. Đây là kiểm bootstrap với mirror Git thật; không tuyên bố đã thử lại đường mạng công khai của helper ở lượt 90. Fetch public upstream và xác minh pin thật đã được thực hiện trước đó ở lượt 29.

## 3. Chạy lại toàn repository và giữ receipt

Đặt gốc gói là working directory. Prefix và output directory phải mới; runner từ chối ghi đè evidence.

```bash
V399_PACKAGE_ROOT="$PWD"
V399_CPU_PY="$V399_PACKAGE_ROOT/venv_cpu/bin/python"
python3 tools/record_run_v3.py \
  --name RERUN_FULL_CPU_01 \
  --cwd "$V399_PACKAGE_ROOT/source" \
  --evidence "$V399_PACKAGE_ROOT/reruns" --timeout 1800 \
  -- env -u PYTHONPATH "$V399_CPU_PY" -m pytest -q \
  --junitxml="$V399_PACKAGE_ROOT/reruns/RERUN_FULL_CPU_01.xml"
```

Lệnh này không lọc CUDA. Trên CPU, các testcase thiếu guard skip vẫn có thể FAIL vì CUDA unavailable; giữ nguyên kết quả đó. Số PASS của selected regressions không thay cho kết quả lệnh full này. Các gate hash/ABI/layout/spec lịch sử còn mở được ghi trong matrix, không làm thành PASS bằng cách đổi expected hashes hàng loạt.

Để xem regression của chính sửa tiếp mà không tự nhận đó là full repo:

```bash
cd "$V399_PACKAGE_ROOT/source"
PYTHONPATH=.:research/zhang_xue/src "$V399_CPU_PY" -m pytest -q tests/test_v399_revision_*.py
```

## 4. Tái lập offline stress CPU có giới hạn

Không phải huấn luyện online dài. Lệnh tự chạy lần lượt 7 cấu hình, mỗi cấu hình 2 lần cùng seed,300 critic updates; giữ replay/schedule cố định. Output phải chưa tồn tại.

```bash
cd "$V399_PACKAGE_ROOT/source"
PYTHONPATH=.:research/zhang_xue/src "$V399_CPU_PY" -m audit.v399_revision.cpu_stress \
  --dataset ../inputs/REAL_REPLAY_512_V398.npz \
  --out ../reruns/CPU_STRESS_SEED44_01 \
  --seed 44 --updates 300 --batch 128 --repeats 2
```

Dữ liệu/hash gốc: `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`. Các case có thể chọn riêng bằng `--cases matd3_vanilla` hoặc `--cases fast_stable fast_stable_uncapped`; chúng vẫn chạy tuần tự. Mỗi case/preset resolve thành nhiều setting: luôn đọc config đã lưu, không gọi đây là LayerNorm-only ablation.

Lượt49 có nhãn max head bound sai do gọi API trả mean. Xem `SUMMARY_CORRECTED.json` và `CHECKPOINT_VERIFICATION.json`; log gốc được giữ. Harness và helper hậu kiểm hiện đã ghi mean/max đúng; regression76/77 bảo vệ cả schema cũ và mới. Zero sat99 không chứng minh tăng reward/PDR/coverage hay hội tụ.

## 5. Kiểm full-session resume bằng CPU World thật

```bash
cd "$V399_PACKAGE_ROOT/source"
PYTHONPATH=.:research/zhang_xue/src "$V399_CPU_PY" -m audit.v399_revision.real_world_resume \
  ../reruns/REAL_WORLD_RESUME_01
PYTHONPATH=.:research/zhang_xue/src "$V399_CPU_PY" -m audit.v399_revision.verify_resume_state \
  ../reruns/REAL_WORLD_RESUME_01/continuous/fast_matd3_simbav2_seed44_E2_T8_cpu_full_session.pt \
  ../reruns/REAL_WORLD_RESUME_01/resumed/fast_matd3_simbav2_seed44_E2_T8_cpu_full_session.pt \
  ../reruns/REAL_WORLD_RESUME_01/BYTE_COMPARISON.json
```

So 14 bước liền với 7 + resume, có actor updates sau warmup. So byte các field có nghĩa và replay đã ghi; không so bytes toàn container `.pt` hoặc vùng chưa khởi tạo. Native learner checkpoint khác full-session checkpoint; các audit trial V398 không được dùng làm production checkpoint.

## 6. Những tùy chọn cần nhớ

- `--world-device cpu --learner-device cpu --mode single_gpu` vẫn là đường CPU: tên mode là tên lịch sử của launcher, không chứng minh có GPU.
- `--learner-device` là alias `--device`; bỏ `--world-device` thì dùng cùng device với learner.
- `--no-use-layer-norm`, `--matd3-pre-tanh-l2 0`, `--actor-head-bound-max 0`, `--critic-warmup-updates 0` là override thật; bỏ cờ thì dùng default của preset.
- `q1_layernorm` áp dụng Canonical MATD3/MASAC; `v399_stable` áp dụng Fast; Flash dùng vanilla cùng các cờ được hỗ trợ.
- `actor_diagnostics_count=0` nghĩa chưa đo actor ở step đó. Không đọc sat99=0 đơn lẻ thành thành công.
- Legacy actor snapshots thiếu metadata có warning và chỉ được kiểm tensor compatibility. Cùng shape chưa đủ chứng minh cùng action semantics.

## 7. GPU sau này trên Clore

Chưa thuê/cài/chạy GPU trong tác vụ này. Khi thực hiện lượt GPU riêng, kiểm máy/driver và requirements trước; dùng root `requirements.txt` theo profile GPU đã chọn, không lấy CPU venv này làm GPU runtime. Đi từ 1 env đến nhiều env, có receipt cho cả learner CUDA và World device. CPU World + CUDA learner dùng bridge với truyền dữ liệu thực; chưa có chứng cứ zero-sync hoặc throughput cho đường mixed-device. Full CUDA World phải có smoke riêng.

Không dùng ngay lệnh1024 env/replay1M/batch2048 làm bước nạp bàn giao. Replay estimator không phải tổng VRAM; one-hot C51 có workspace theo atoms². Cần kiểm peak memory và cùng-seed CUDA trước khi chạy dài/đa seed.

## 8. Phạm vi file trong ZIP

Gói portable chứa **4.941 tệp full source**, các ZIP đầu vào nguyên bản (ZIP nguồn V398 vẫn nằm bên trong ZIP bàn giao V398), hai PDF, replay NPZ, toàn bộ báo cáo/evidence lịch sử có trong source, 11 báo cáo V399 gốc, các log/XML/receipt/config/seed/schedule mới và helper tái lập. Các bản probe hoặc log sai được giữ kèm bản sửa; không xóa thất bại để làm đẹp kết quả.

**23 checkpoint binary mới, tổng 1.016.661.796 byte (khoảng 0,947 GiB), không nằm trong ZIP portable.** Chúng được giữ nguyên trên Sandbox trong `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/`. `reports/PORTABLE_EVIDENCE_EXPORT_MANIFEST.json` liệt kê từng đường dẫn, kích thước và SHA256 của phần giữ tại Sandbox, cùng danh sách các file đã xuất. Log, config, kết quả kiểm checkpoint và lệnh tái tạo các checkpoint này vẫn có trong ZIP. Vì vậy “full code và log” không đồng nghĩa mọi weight binary đều được nhúng vào gói.

Không đóng gói venv, cache hoặc thư mục `.git`. Portable source giữ đủ code vendored; 25 tệp upstream không phải code (23 asset và hai `.gitignore`) cùng Git metadata được khôi phục bằng `tools/restore_upstream_checkout.py` khi cần chạy source-provenance tests ở máy khác. Cây Sandbox đã có prerequisite này. Helper đã qua lượt 90 từ một bản vendored mới với mirror Git thật; nhánh lấy trực tiếp qua Internet không được coi là một smoke mạng mới ở lượt 90.

`reports/SOURCE_TREE_SHA256_V399R1.json` kiểm toàn bộ source portable; `PACKAGE_CONTENTS_SHA256.json` kiểm mọi thành viên khác của ZIP và tự loại chính nó khỏi phép hash đệ quy. SHA256 toàn ZIP được cung cấp ở file `.sha256` bên ngoài sau khi đóng gói. Không dùng hash có phạm vi của runner thay cho hash đầy đủ của archive.

Xem `reports/CHANGE_INVENTORY_V399R1.json` và hai file diff để biết chính xác file nào đổi so với V398 hoặc so với overlay V399. Hash toàn ZIP nằm trong file `.sha256` đi kèm; `PACKAGE_CONTENTS_SHA256.json` kiểm từng thành viên. Chạy `python3 tools/verify_delivery.py PATH_TO_THIS_ZIP` để kiểm CRC và manifest.
