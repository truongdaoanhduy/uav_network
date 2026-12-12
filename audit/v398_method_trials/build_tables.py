"""Render exact measured V398 values; no estimated or interpolated rows."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def link(r):
    label=r['case']+(' (lặp cùng seed)' if '_REPEAT_' in Path(r['source']).stem else '')
    return f"[{label}](../../{r['source']})"


def main():
    rows=json.loads((HERE/'EXPERIMENTS_V398.json').read_text())['experiments']
    text=['# V398 — bảng kết quả đo thực tế','',
          'Mỗi link case mở raw JSON; file `.log` và `_RECEIPT.json` cùng prefix chứa lệnh, thời gian và hash.',
          'Đơn vị saturation là %. IG dùng output clamp nên tỷ lệ sát biên của IG không được gọi là bão hòa tanh.',
          'Peak chỉ tính tại checkpoint đã đo. Không gộp lịch minibatch V397 vào bảng V398.','']
    groups={}
    for r in rows:
        key=(r['online'],r['device'],r['critic_updates'],r['seed'])
        groups.setdefault(key,[]).append(r)
    for (online,device,updates,seed),rs in sorted(groups.items()):
        text += [f"## {'World online' if online else 'Replay cố định'} — {device}, seed {seed}, {updates} critic updates",'']
        if online:
            text += ['| Case | Actor updates | sat95 | sat99 | Return | Coverage | Energy (J) | Unsafe flag | Route entropy |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in rs:
                e=r['run_summary']['last_eval']
                text.append(f"| {link(r)} | {r['actor_updates']} | {r['final_sat95_pct']:.4f} | {r['final_sat99_pct']:.4f} | {e['eval_return_mean']:.3f} | {e['eval_coverage_mean']:.4f} | {e['eval_energy_mean']:.3f} | {e['eval_collision_rate']:.4f} | {r['route_entropy_mean']:.5f} |")
            text += ['', 'Saturation đo trên minibatch cuối của training, còn return/coverage đo trên 4 eval worlds. Một training seed, không phải bốn seed học độc lập. Unsafe flag là chỉ báo hình học, không đếm va chạm vật lý.','']
        else:
            text += ['| Case | Actor updates | sat95 | sat99 | Peak sat99 | Max raw logit | Mean feature norm | Head norm | Max row norm + abs bias | Mean mapping Jacobian row norm | Jacobian rows <1e-6 (%) |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in rs:
                vals=[r[k] for k in ('final_sat95_pct','final_sat99_pct','sampled_peak_sat99_pct','raw_abs_max','feature_norm_mean','continuous_head_weight_norm','head_weight_plus_bias_max','mapping_J_row_norm_mean','mapping_J_row_under1e6_pct')]
                text.append(f"| {link(r)} | {r['actor_updates']} | "+' | '.join(f'{v:.5f}' for v in vals)+' |')
            text += ['', 'Head row norm + abs bias là cận logit chỉ khi feature norm ≤1; điều kiện này có ở Fast trong phép đo, không có ở Canonical. Jacobian ở đây gồm mapping đĩa XY và RF; nó không phải toàn bộ Jacobian actor theo observation.','']
    path=ROOT/'docs/v398_method_trials/RESULT_TABLES_V398.md'
    path.write_text('\n'.join(text)+'\n')
    print(json.dumps({'rows':len(rows),'groups':len(groups),'path':str(path)}))


if __name__=='__main__':
    main()
