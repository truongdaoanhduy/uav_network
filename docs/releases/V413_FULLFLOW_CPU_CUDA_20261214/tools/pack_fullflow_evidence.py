#!/usr/bin/env python3
from pathlib import Path
import zipfile,hashlib,json
R=Path('/root/V413_FULL_FLOW_VERIFICATION_20261214')
SOURCE=Path('/root/UAV_NETWORK_V413_P3_LOW_VERIFIED_PARTIAL_FULL_SOURCE_CPU_CUDA_20261214.zip')
OUT=Path('/tmp/v411_transfer/UAV_NETWORK_V413_FULL_FLOW_E2E_CPU_CUDA_REPORT_SOURCE_20261214.zip')
assert (R/'reports/FULL_FLOW_VERIFICATION_V413_RESULTS.json').exists()
assert SOURCE.exists()
files=[]
for section in ('reports','evidence_cpu','evidence_cuda','tools','rejected_trials'):
    for p in (R/section).rglob('*'):
        if p.is_file() and p.suffix not in ('.pyc','.pyo') and p.stat().st_size<25_000_000:files.append((p,section+'/'+p.relative_to(R/section).as_posix()))
for d in sorted((R/'checkpoints').iterdir()):
    if d.is_dir():
        for p in d.glob('*_manifest.json'):
            files.append((p,'model_checkpoint_manifests/'+d.name+'/'+p.name))
        for p in d.glob('*_policy_optimizer.pt'):
            if 'cuda' in d.name:files.append((p,'model_gpu_short_run_policies/'+d.name+'/'+p.name))
files.append((SOURCE,'full_verified_v413_source/'+SOURCE.name))
archive_names=[name for _,name in files]
assert len(archive_names)==len(set(archive_names))
OUT.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
    for p,name in files:
        z.write(p,arcname=name,compress_type=(zipfile.ZIP_STORED if name.startswith('full_verified_v413_source/') else zipfile.ZIP_DEFLATED))
with zipfile.ZipFile(OUT) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)
    assert 'reports/00_READ_FIRST_V413_FULLFLOW_VI.md' in z.namelist()
    assert 'evidence_cuda/08_REAL_WARP_1000TICK_2ENV_GPU.log' in z.namelist()
    assert 'evidence_cuda/09_GPU_1024ENV_36TICK_STRESS.log' in z.namelist()
digest=hashlib.sha256(OUT.read_bytes()).hexdigest()
(R/'reports/FULL_FLOW_VERIFICATION_ARCHIVE_SHA256.txt').write_text(f'{digest}  {OUT.name}\n')
print(json.dumps({'path':str(OUT),'size_bytes':OUT.stat().st_size,'sha256':digest,'archive_entries':len(files),
 'model_policies_included':[name for _,name in files if name.startswith('model_gpu_short_run_policies')],
 'full_session_checkpoints_included':False},indent=2))
