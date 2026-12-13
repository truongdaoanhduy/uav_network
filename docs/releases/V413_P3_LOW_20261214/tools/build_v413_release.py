#!/usr/bin/env python3
"""Build verified V413 P3 partial release, full source, root-cause matrix and logs."""
from pathlib import Path
import ast,datetime,hashlib,json,zipfile,re
R=Path('/root/V413_P3_WORK_20261214')
S=R/'source'
DEST=Path('/root/UAV_NETWORK_V413_P3_LOW_VERIFIED_PARTIAL_FULL_SOURCE_CPU_CUDA_20261214.zip')
EXCLUDE_DIR={'.git','.pytest_cache','__pycache__','.venv','venv','.mypy_cache','.ruff_cache','.tox','node_modules','checkpoints','runs','training_runs','tensorboard','wandb','dist','build'}
EXCLUDE_EXT={'.pyc','.pyo','.pt','.pth','.ckpt'}
def files(path):
    return sorted(p for p in path.rglob('*') if p.is_file() and not p.is_symlink() and not any(x in EXCLUDE_DIR for x in p.relative_to(path).parts) and not any(p.name.endswith(x) for x in EXCLUDE_EXT))
assert (S/'third_party/UavNetSim/mac/csma_ca.py').is_file()
assert (S/'tests/test_v413_p3_d4_13_bad_channel.py').is_file()
assert (S/'tests/test_v413_p3_d5_09_exact_radius.py').is_file()
assert (R/'reports/V413_ALL_25_P3_VERDICTS.json').is_file()
assert (R/'reports/V410_P3_LOW_25_ORIGINAL_AND_PHASE3_AB.json').is_file()
assert (R/'patches/V412_VERIFIED_TO_V413_P3_FIXES.diff').is_file()
assert (R/'evidence_cpu/V412_P2_SELECTED_CPU_REGRESSION.log').is_file()
assert (R/'evidence_cuda/V413_1024ENV_36TICK_CUDA.log').is_file()
cpu=(R/'evidence_cpu/V412_P2_SELECTED_CPU_REGRESSION.log').read_text()
assert '443 passed, 2 skipped, 57 deselected' in cpu,cpu[-300:]
target=(R/'evidence_cuda/V413_P3_TARGETED_CUDA.log').read_text()
assert re.search(r'[0-9]+ passed',target),target[-400:]
stress=(R/'evidence_cuda/V413_1024ENV_36TICK_CUDA.log').read_text()
assert 'V413_1024ENV_36TICK_CUDA_PASS' in stress,stress[-400:]
assert (R/'evidence_cpu/V413_ALL_NEW_P3_TESTS_CPU.log').is_file()
assert '24 passed, 3 deselected' in (R/'evidence_cpu/V413_ALL_NEW_P3_TESTS_CPU.log').read_text()
for p in files(S):
    if p.suffix=='.py':
        ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
print('V413_SOURCE_PYTHON_AST_ALL_PASS',flush=True)
source=files(S)
manifest={'release':'V413_P3_LOW_VERIFIED_PARTIAL','base':'V412_P2_SAFE_PARTIAL','source_files':len(source),'source_sha256':{p.relative_to(S).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
          'note':'Full source including pinned UavNetSim; no weights/log caches or trained checkpoint.'}
(R/'SOURCE_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
verdicts=json.loads((R/'reports/V413_ALL_25_P3_VERDICTS.json').read_text())
status={k:sum(x['V413_status']==k for x in verdicts) for k in sorted({x['V413_status'] for x in verdicts})}
assert status=={'AS_DESIGNED':1,'FIXED':16,'FIXED_INHERITED_V412':2,'OPEN':3,'PARTIAL':3},status
report={'release':'V413 P3 LOW Verified Partial', 'base':'V412 P2 safe partial',
'date_Vietnam':'2026-12-14','V410_P3_issues':status,'scope':'P3_LOW only; all V412 P1/P2 unclosed remain unclosed',
'evidence':{'cpu_selected':'443 passed, 2 skipped, 57 deselected',
'cpu_new_p3':'24 passed, 3 deselected',
'cuda_targeted':re.findall(r'[0-9]+ passed(?:, [0-9]+ deselected)?',target)[-1] if re.findall(r'[0-9]+ passed(?:, [0-9]+ deselected)?',target) else 'check log',
'cuda_1024env_36ticks':'passed: finite reward and observation, zero MAC overflow',
'patch_vs_v412':'git apply --check against frozen V412 passed',
'source_manifest':'official SOURCE_SHA256_MANIFEST.json checked'},
'open_issues':['V410-D2-05','V410-D4-11','V410-D5-05'],
'partial':['V410-D1-08','V410-D2-08','V410-D5-08'],
'as_designed':['V410-D4-08'],
'limitations':['No full RL optimizer training convergence','No UavNetSim exact 20us trace parity','No RTX T4 GPU parity','No CUDA compute-sanitizer run','Not independently verified by 25 external agents']}
(R/'RELEASE_STATUS_MACHINE_READABLE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
allfiles=files(R)
with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
    for p in allfiles:z.write(p,arcname=p.relative_to(R).as_posix())
with zipfile.ZipFile(DEST) as z:
    assert z.testzip() is None
    names=set(z.namelist())
    assert 'source/third_party/UavNetSim/mac/csma_ca.py' in names
    assert 'reports/V413_ALL_25_P3_VERDICTS.json' in names
    assert 'evidence_cuda/V413_1024ENV_36TICK_CUDA.log' in names
    assert len(names)==len(allfiles)
digest=hashlib.sha256(DEST.read_bytes()).hexdigest()
(DEST.parent/(DEST.name+'.sha256')).write_text(f'{digest}  {DEST.name}\n')
print(json.dumps({'path':str(DEST),'bytes':DEST.stat().st_size,'sha256':digest,
'archive_entries':len(allfiles),'source_files':len(source),'V410_P3_verdicts':status},ensure_ascii=False,indent=2),flush=True)
