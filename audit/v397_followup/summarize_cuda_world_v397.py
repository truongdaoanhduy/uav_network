"""Summarize completed CUDA World trial receipts without claiming parity."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    cases = []
    for path in sorted((HERE / 'evidence/gpu').glob('GPU_FULL_WORLD*.json')):
        data = json.loads(path.read_text())
        if data.get('schema') != 'V397_BOUNDED_CUDA_WORLD_TRIAL':
            continue
        cases.append((path, data))
    lines = ['# V397 — trạng thái các lượt thử full CUDA World', '',
        'Bảng này được sinh từ receipt đã hoàn tất. Build hoàn tất, smoke chạy được '
        'và scientific parity là ba mức bằng chứng khác nhau.', '',
        '| Lượt | Thời gian s | Exit code của child | Bước CUDA đã quan sát | Pass marker |',
        '|---|---:|---:|---:|---|']
    labels = {
        'GPU_FULL_WORLD_WARM_NOINLINE_ALL_600S': 'No-inline, PTX mặc định',
        'GPU_FULL_WORLD_FORWARD_ONLY_NOINLINE_ALL_600S': 'Forward-only toàn cục',
        'GPU_FULL_WORLD_FORWARD_UNROLL0_NOINLINE_ALL_600S': 'Forward-only + unroll 0',
        'GPU_FULL_WORLD_CUBIN_UNROLL0_NOINLINE_ALL_600S': 'CUBIN + unroll 0, O3',
        'GPU_FULL_WORLD_CUBIN_OPT0_UNROLL0_NOINLINE_ALL_600S': 'CUBIN + unroll 0, O0',
    }
    order = {name: i for i, name in enumerate(labels)}
    cases.sort(key=lambda case: (order.get(case[0].stem, len(order)), case[0].name))
    for path, data in cases:
        link = '../../' + path.relative_to(ROOT).as_posix()
        lines.append(f"| [{labels.get(path.stem, path.stem)}]({link}) | {data['wall_s']:.3f} | "
                     f"{data['exit_code']} | {data['cuda_steps_observed']} | "
                     f"{'có' if data['world_pass_markers'] else 'không'} |")
    passed = [path.stem for path, data in cases if data['exit_code'] == 0
              and data['cuda_steps_observed'] >= 8 and data['world_pass_markers']]
    lines += ['', f'**Số lượt đạt smoke 8 bước: {len(passed)}.**', '',
        'Các lượt noinline-all nằm trong cây thử nghiệm V396 cô lập. Source gốc, '
        'patch 39 file/156 function và manifest của cây thử có trong '
        '`audit/v396_matd3_followup/evidence/gpu/TRY_NOINLINE_ALL.patch` và manifest cùng tên. '
        'Receipt ghi hash các Python file thật được dùng. Không promote các tùy chọn compiler '
        'hay noinline vào World production.', '',
        'Lượt WARM cho phép cache, nhưng đường cache thực tế là '
        '`/workspace/v396-warp-cu12-cache/1.18.0/1.18.0`; có cache miss. '
        'Không dùng tên file để gọi nó là benchmark warm cache.', '',
        'Lượt forward-only bị dừng chủ động sau khi đọc source xác nhận MAC đã tắt '
        'backward sẵn và dùng cùng PTX. Child exit -15 do SIGTERM, tương ứng launcher '
        'exit 241 ở shell; xem STOP_REASON.json. Không ghi lượt này thành timeout tự nhiên.', '',
        'Tắt unroll giảm source CUDA 1.071.283 → 977.361 byte, nhưng PTX chỉ giảm '
        '57.647.501 → 57.626.801 byte. Lượt này vẫn timeout 600 giây tại load/JIT. '
        'Đó là bằng chứng rằng thay đổi unroll đã thử chưa giải quyết nút thắt.', '',
        'CUBIN được thử để chuyển phần biên dịch GPU ra khỏi driver PTX JIT khi nạp. '
        'Nếu timeout ở build_cuda, việc đổi định dạng chỉ chuyển công việc sang bước build, '
        'chưa giải quyết độ phức tạp compiler. Các tùy chọn optimization-level, nếu có, '
        'được ghi riêng trong command/receipt.', '',
        '**Scientific parity, hiệu năng production và hội tụ: chưa chứng minh.** '
        'Ngay cả một smoke pass chỉ chứng minh số bước cụ thể trong receipt. '
        'Kết quả online learner của báo cáo chính vẫn là CPU World + CUDA learner.', '',
        'Tái chạy launcher với --trial-root trỏ tới một bản sao cô lập đã áp đúng patch, '
        '--cache-dir là thư mục cache được tạo trước, và --out-prefix mới. '
        'Giữ log và receipt; không ghi đè evidence cũ.', '']
    out = ROOT / 'docs/v397_root_cause/GPU_WORLD_STATUS_V397.md'
    out.write_text('\n'.join(lines))
    print(json.dumps({'completed_trials': len(cases), 'smoke_pass_cases': passed,
                      'scientific_parity_proven': False}))


if __name__ == '__main__':
    main()
