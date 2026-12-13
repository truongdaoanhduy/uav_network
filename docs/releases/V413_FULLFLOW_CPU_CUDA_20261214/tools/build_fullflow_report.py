#!/usr/bin/env python3
from pathlib import Path
import json,re,hashlib,zipfile
R=Path('/root/V413_FULL_FLOW_VERIFICATION_20261214')
original=Path('/root/UAV_NETWORK_V413_P3_LOW_VERIFIED_PARTIAL_FULL_SOURCE_CPU_CUDA_20261214.zip')
def load(rel):return (R/rel).read_text()
def require(rel,phrase):
    assert phrase in load(rel),(rel,phrase)
checks={
 'manifest_source':('reports/01_SOURCE_MANIFEST.log','4076 source checksums'),
 'manifest_scenario':('reports/01_SOURCE_MANIFEST.log','267 source checksums'),
 'cpu_baseline':('evidence_cpu/02_CORE_CPU_SUITE.log','443 passed, 2 skipped, 57 deselected'),
 'cpu_p2_p3_e2e':('evidence_cpu/03_P1_P2_P3_E2E_CHECKPOINT_CPU.log','47 passed, 6 deselected'),
 'cuda_e2e':('evidence_cuda/05_E2E_P2_P3_NUMERICAL_CUDA_TESTS.log','11 passed, 13 deselected'),
 'cpu_long_harness':('evidence_cpu/07_LONG_HORIZON_HARNESS_CPU_SMOKE.log','V413_LONG_HORIZON_REAL_WARP_FULLFLOW_PASS'),
 'cuda_1000tick':('evidence_cuda/08_REAL_WARP_1000TICK_2ENV_GPU.log','V413_LONG_HORIZON_REAL_WARP_FULLFLOW_PASS'),
 'cuda_1024env':('evidence_cuda/09_GPU_1024ENV_36TICK_STRESS.log','V413_1024ENV_36TICK_CUDA_PASS'),
}
for key,(path,phrase) in checks.items():require(path,phrase)
train=[]
for algo,dim in [('matd3',91),('masac',92)]:
 for device,envs,tag in [('cpu',8,'cpu'),('cuda',64,'cuda_0')]:
    d=R/'checkpoints'/f'{algo}_{tag}_obs{dim}'
    name=f'{algo}_seed44_E{envs}_T20_{device}'
    meta=json.loads((d/(name+'_manifest.json')).read_text())
    assert meta['source_mode']=='real_neighbor82' and meta['completed_outer_steps']==12 and meta['completed_updates']==10
    assert meta['exact_resume_supported']
    cp=d/(name+'_full_session.pt')
    assert cp.is_file() and cp.stat().st_size>10000
    log=R/('evidence_cpu' if device=='cpu' else 'evidence_cuda')/(f'04_{algo.upper()}_REAL_WARP_FULL_FLOW_CPU_RUNNER.log' if device=='cpu' else f'06_{algo.upper()}_REAL_WARP_GPU_RUNNER.log')
    assert 'REAL_WARP_TRAINING_FULL_CHECKPOINT_AND_RESUME_PASS' in log.read_text()
    train.append({'algo':algo,'device':device,'obs_dim':dim,'envs':envs,
                  'outer_steps':12,'optimizer_updates':10,'checkpoint_resume':'PASS',
                  'full_checkpoint':str(cp),'bytes':cp.stat().st_size,'log':str(log.relative_to(R))})
long=json.loads(load('reports/08_REAL_WARP_1000TICK_2ENV_GPU_SUMMARY.json'))
assert long['global_ticks']==1000 and long['envs']==2 and long['overflow']==0 and long['episode_boundaries']>0
raw=load('evidence_cuda/09_GPU_1024ENV_36TICK_STRESS.log')
m=re.search(r'^FINAL (\{.*\})$',raw,re.M)
assert m,'Missing CUDA FINAL summary'
stress=json.loads(m.group(1))
assert stress['envs']==1024 and stress['ticks']==36 and stress['overflow_sum']==0 and stress['finite_obs']
assert raw.count('reward_is_finite True')==4
sha=hashlib.sha256(original.read_bytes()).hexdigest()
assert sha=='e4c347c228ed86db73926f58b680888c51879f1a30c248b95801bbc65d688e7e'
result={'release':'V413_FULL_FLOW_CPU_CUDA_VERIFIED','source_zip_sha256':sha,
        'original_source_archive':original.name,'host':'Vast NVIDIA RTX3060 12GB',
        'checks':{name:{'log':pair[0],'status':'PASS'} for name,pair in checks.items()},
        'train':train,'cuda_1000tick':long,'cuda_1024env_36tick':stress,
        'unresolved_p3':['V410-D2-05','V410-D4-11','V410-D5-05'],
        'partial_p3':['V410-D1-08','V410-D2-08','V410-D5-08'],
        'not_proven':['16-env 1000-tick completion: stopped due slow throughput','20k-episode convergence','exact UavNetSim packet-trace parity','whole 708-file pytest suite','CUDA compute-sanitizer','T4 hardware']}
(R/'reports/FULL_FLOW_VERIFICATION_V413_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
report=['# V413 — Full-flow verification CPU và GPU',
        '',
        'Mã nguồn không thay đổi, lấy từ bản phát hành V413 P3 verified partial, CUDA Vast RTX 3060 12 GiB.',
        '',
        '## Chuỗi xử lý đã kiểm tra',
        'Khởi tạo scene -> reset -> actor observations 91D/92D -> điều khiển chuyển động XY + HELLO/DATA/ACK learned powers + next-hop -> PHY/MAC/CCA/CSMA-CA, queue, ACK -> sensing/DS, GCS fusion, blackout -> reward & energy -> GPU replay -> MATD3/MASAC updates -> checkpoint & exact resume -> eval & auto-reset.',
        '',
        '## Bằng chứng',
        '- Kiểm tra SHA source: 4.076 + 267 mục PASS.',
        '- CPU regression: 443 passed, 2 skipped, 57 deselected.',
        '- CPU P2/P3/checkpoint/fullflow bổ sung: 47 passed, 6 deselected.',
        '- CUDA E2E/numeric: 11 passed, 13 deselected.',
        '- CPU harness 30 ticks x 4 env: PASS.',
        f"- GPU dài: 1000 ticks x 2 env, {long['episode_boundaries']} episode boundaries, overflow {long['overflow']}, GCS received {long['final_received_at_gcs']} (counters at cutoff, reset per episode).",
        '- GPU quy mô: 1024 env x 36 tick, reward/observation finite, overflow 0.',
        '- 16-env long trial incomplete after >=250 ticks because measured throughput was slow; exact performance bottleneck not profiled; see rejected_trials; NOT PASS.',
        '',
        '## Huấn luyện thật trên môi trường Warp Neighbor82',
        '| Algorithm | Device | Obs | Worlds | Outer steps | Network updates | Resume |',
        '|---|---|---:|---:|---:|---:|---|']
for x in train:
    report.append(f"| {x['algo'].upper()} | {x['device']} | {x['obs_dim']} | {x['envs']} | 12 | 10 | PASS, step 8->12 |")
report.extend(['','## Phạm vi/giới hạn',
'Đây là bài chạy full-flow integration. Không chứng minh hội tụ RL 20.000 episode, chất lượng tối ưu hay chính xác source UavNetSim ở mức trace. Kịch bản Neighbor82 học next-hop, không phải DSDV đầy đủ của UavNetSim.',
'Các P3 chưa sửa: D2-05 (Kahan zombie nếu bỏ preflight), D4-11 (legacy rx_lock/capture), D5-05 (module >500LOC). D1-08/D2-08/D5-08 mới một phần. Các P2 chưa đóng từ V412 vẫn chưa được coi là xong.',
'Bản kiểm chứng này dùng RTX 3060, chưa kiểm tra GPU T4x2 hoặc CUDA sanitizer.',
'','## Nội dung gói',
'File mã nguồn V413 gốc, báo cáo JSON/Markdown, scripts tái hiện, CPU/CUDA logs và manifest checkpoint. Full-session checkpoints lưu trên Vast theo paths trong JSON vì mỗi file GPU trên 100MB; không tự nhận đã đính kèm full weights.'])
(R/'reports/00_READ_FIRST_V413_FULLFLOW_VI.md').write_text('\n'.join(report)+'\n')
print('FULLFLOW_EVIDENCE_REPORT_PASS',len(checks),'gates,',len(train),'training runs,',long['episode_boundaries'],'episode ends')
