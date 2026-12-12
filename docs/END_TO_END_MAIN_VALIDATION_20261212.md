# Biên bản kiểm chứng E2E launcher vào main - 12/12/2026

## Nguồn và giới hạn

- Base trước commit: `361c9a6968dd7466c82a23fb9a70b0176566f52c` trên `main`.
- Không sửa MATD3, MASAC, các Warp kernels, World adapter, PHY/MAC, reward hay replay.
- Mục đích của thay đổi: một entrypoint **chọn đúng backend**, lưu log/receipt, kiểm tra output an toàn; **không thay thế** source thuật toán.
- Kiểm tra trên máy CPU Sandbox (Python 3.12.3, PyTorch 2.7.1+cpu, Warp 1.18.0), không có smoke CUDA.
- Mỗi output được lưu ngoài Git; không commit checkpoint hoặc dữ liệu replay.

## Bằng chứng từ chạy thật (không chỉ `--dry-run`)

| Luồng được chạy | World | Budget | Kết quả | Artifact nguồn |
|---|---|---|---|---|
| `cpu-world --algo matd3 --smoke` | **V399R1 real CPU** | 1 World, 8 collector steps, warmup 2, eval horizon 8 | PASS / exit 0; **6 critic, 3 actor updates** | `/home/aduy/Downloads/UAV_E2E_VERIFY_REAL_CPU_MATD3_20261212` |
| `cpu-world --algo masac --smoke` | **V399R1 real CPU** | 1 World, 8 collector steps, warmup 2, eval horizon 8 | PASS / exit 0; **6 critic, 6 actor updates** | `/home/aduy/Downloads/UAV_E2E_VERIFY_REAL_CPU_MASAC_20261212` |
| `fp32-unified --algo matd3 --self-test` | **Synthetic**, KHÔNG phải Warp World | 2 World, 4 outer steps, warmup 1, 2 learner updates | PASS / exit 0 | `/home/aduy/Downloads/UAV_E2E_VERIFY_SYNTHETIC_MATD3_20261212` |
| `fp32-unified --algo masac --self-test` | **Synthetic**, KHÔNG phải Warp World | 2 World, 4 outer steps, warmup 1, 2 learner updates | PASS / exit 0 | `/home/aduy/Downloads/UAV_E2E_VERIFY_SYNTHETIC_MASAC_20261212` |

**Unified trainer với World V399R1 thật và cập nhật learner:** đã chạy thêm `fp32-unified --algo matd3 --learner-device cpu --world-device cpu` với **2 World, 12 outer steps, warmup 2, batch 4, 10 learner updates, held-out evaluation**. Exit code 0, manifest ghi `source_mode=real_neighbor82`, `completed_outer_steps=12`, `completed_updates=10`. Receipt: `/home/aduy/Downloads/UAV_E2E_VERIFY_UNIFIED_REAL_CPU_MATD3_TRAIN_20261212/`. SHA256 log: `45b0ad2876afc44ce61771083a34918271c6737df3ce82effcf138db5b40771f`. Có policy/optimizer checkpoints ngoài Git. Kết quả chỉ chứng minh đường chạy end-to-end ngắn với cập nhật train thật trên CPU; không suy ra hội tụ, matured-PDR hoặc CUDA pass.

Cả hai case real CPU World đều có `RESULT.json`, `PROTOCOL.json`, `WORLD_SOURCE_MANIFEST.json`, `EVAL_INITIAL.json`, trace và `learner.pt`. Các case unified synthetic có `E2E_RUN.log`, `E2E_LAUNCH.json` và checkpoint riêng.

**Runtime World source hash, cả hai case real CPU:** `f8cd29a54de50a5d1a3b7d1e396cc06c55a5b17d07a9d5f282e0d06089b893c0`. Khớp tập 469 source-files của gói bàn giao World V399R1 trước đó.

### Hash log (SHA256)

| Run | `E2E_RUN.log` |
|---|---|
| MATD3 / real CPU | `4253226c677c8ab8d3d03bcb901d41cc3660331dc04ebf9468f96cd50ff21714` |
| MASAC / real CPU | `23272125c0a88c3b534542c9820174c51b5399eaaab02b690739c1dccd677660` |
| MATD3 / synthetic | `a5b9864918ab5868592308813fcdbf30feff57017610e9195da7704b2bc0aa21` |
| MASAC / synthetic | `a59770463fbe26ad166b0df693f1c1d04d90dd54300f569eddafffb375f55d8f` |

## Kiểm tra contract

- `tests/test_e2e_entrypoint_v399r1.py`: **17 PASS** (dry-run, real-vs-synthetic distinction, config selection, reserved flags, no overwrite, no write inside repo, bash passthrough).
- `baselines/matd3_masac/tests`: **26 PASS**.
- **Tổng: 43/43 PASS** với `PYTHONPATH` đặt đúng package root.
- Lệnh kiểm:

```bash
cd /path/to/uav_network
export PYTHONPATH="$PWD:$PWD/baselines/matd3_masac/src:$PWD/research/zhang_xue/src"
python -m pytest -q tests/test_e2e_entrypoint_v399r1.py baselines/matd3_masac/tests
```

Đã thử chạy gộp mà **không** khai báo `PYTHONPATH`: lỗi collection `ModuleNotFoundError: uav_baselines`. Đã chạy lại với đúng `PYTHONPATH` và đạt 43 PASS. Đây là lỗi ở cách gọi tests, không phải kết luận số test package thất bại.

## Điều KHÔNG được suy ra

1. Không suy từ 8 collector steps rằng policy đã hội tụ. Hai test real CPU có coverage cuối = 0 do budget rất ngắn; các return âm ở smoke không là kết quả benchmark.
2. Không suy từ synthetic self-test rằng Warp World GPU, radio PHY hoặc thuật toán trên Clore đã chạy.
3. Chưa chạy full 512-step study mới, chưa thực thi production-style unified trên CUDA, chưa chạy 20k episodes.
4. Full World V399R1 test suite vẫn còn lỗi được ghi trong báo cáo nguồn (179 failure elements/174 identities, CLI 3.821 passed, 255 skipped).
5. Không dùng các output smoke này để chọn thuật toán MATD3 vs MASAC tốt hơn.

Tham chiếu: [Tài liệu flow end-to-end](END_TO_END_MAIN_V399R1_VI.md), [Luồng V399R1 của prototype](START_HERE_LATEST_FLOW_V399R1_VI.md).
