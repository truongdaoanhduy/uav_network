#!/usr/bin/env python3
"""Create self-contained V386 full source archive + original 99-claim ZIP and logs.

Run after git commit; for reproducibility a manifest hashes every archive entry.
"""
from __future__ import annotations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess, hashlib, io, csv, json, re
ROOT=Path(__file__).resolve().parents[2]
PARENT=Path('/home/aduy/Downloads/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210.zip')
AUDIT=Path('/home/aduy/Downloads/V385_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip')
OUTPUT=Path('/home/aduy/Downloads/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210.zip')
OLD_PREFIX='V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/'
NEW_PREFIX='V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/'
ALLOWED={'.py','.yaml','.yml','.json','.toml','.md','.sh','.txt','.ini','.cfg','.csv','.log'}
DENY={'__pycache__','.git','.venv','checkpoints','runs','logs','results','.pytest_cache','video','images'}

def accept(relative:str):
    q=Path(relative)
    return q.suffix.lower() in ALLOWED and not bool(DENY.intersection(q.parts))
def sha(data:bytes)->str:return hashlib.sha256(data).hexdigest()
entries={}
with ZipFile(PARENT) as prev:
    for full in prev.namelist():
        if not full.startswith(OLD_PREFIX) or full.endswith('/'):continue
        rel=full[len(OLD_PREFIX):]
        if rel in ('SHA256_MANIFEST.tsv','BUILD_INFO.json','README_DOWNLOAD.md'):continue
        if rel.startswith('SOURCE/'):
            source=ROOT/rel.removeprefix('SOURCE/')
            entries[rel]=source.read_bytes() if source.is_file() else prev.read(full)
        else:entries['PRIOR_V385_'+rel]=prev.read(full)

# Every tracked source on the V386 branch, including code absent from the
# curated V385 archive. Do not include weights, checkpoints, render or git.
for raw in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).split(b'\0'):
    if not raw:continue
    rel=raw.decode();p=ROOT/rel
    if accept(rel) and p.is_file():entries['SOURCE/'+rel]=p.read_bytes()

# Ensure all newest logs and reports appear despite gitignore settings.
for p in sorted((ROOT/'docs/v386_cpu_audit').rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(ROOT).as_posix()
    if accept(rel):
        entries['SOURCE/'+rel]=p.read_bytes()
        if rel.startswith('docs/v386_cpu_audit/CPU_EVIDENCE/'):
            entries['CPU_EVIDENCE_V386/'+p.name]=p.read_bytes()
for p in sorted((ROOT/'tests').glob('test_v386*.py')):
    entries['SOURCE/'+p.relative_to(ROOT).as_posix()]=p.read_bytes()
input_zip_bytes=AUDIT.read_bytes()
entries['INPUT_ORIGINAL_V385_99_ISSUE_AUDIT.zip']=input_zip_bytes
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'third_party/UavNetSim',text=True).strip()
info={'branch':'audit/v386-v385-independent-deep-audit-cpu','commit':head,
    'baseline_v385':'9708470ec3ff5447b07f45ceefd72a61ff3710e4','uavnetsim_pin':pin,
    'input_audit_zip_sha256':sha(input_zip_bytes),
    'source':'Full curated V385 source overlaid with V386 git tracked source and original ZIP; no generated model weights',
    'scope':'CPU RED/GREEN bounded fixes; 99 claims individually adjudicated (12 fixed tested, 11 partial, 76 unverified)',
    'gpu':'not tested; CUDA driver unavailable','episode_convergence':'not tested (4 worlds x16 steps only)',
    'regression_log':'SOURCE/docs/v386_cpu_audit/CPU_EVIDENCE/023_full_regression_v386.log',
    'claim_matrix':'SOURCE/docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv'}
entries['BUILD_INFO.json']=json.dumps(info,indent=2,ensure_ascii=False).encode()
entries['README_DOWNLOAD.md']='''# V386 Full source + audit evidence

- Start with `SOURCE/docs/v386_cpu_audit/FINAL_REPORT_V386_SEQUENTIAL_CPU_AUDIT.md`.
- Audit all 99 claims in `SOURCE/docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`.
- Per-issue causes, auditor recommendations and missing independent tests: `99_ISSUE_ROOT_CAUSES_ACTIONS_AND_OPEN_GAPS_V386.md`.
- Original uploaded V385 deep audit unmodified: `INPUT_ORIGINAL_V385_99_ISSUE_AUDIT.zip`, or extracted `SOURCE/docs/v386_cpu_audit/ORIGINAL_AUDIT/`.
- V385 baseline artifacts + upstream UavNetSim source/pin preserved from previous full-source ZIP in `PRIOR_V385_*` and `SOURCE/third_party/UavNetSim/`.
- Run `PYTHONPATH=$PWD/research/zhang_xue/src:$PWD python -m pytest -q tests/test_v386_*.py` in SOURCE/.
- Full pytest regression exact command/exclusions: `SOURCE/docs/v386_cpu_audit/CPU_EVIDENCE/022_full_regression_command.json`.
- This archive does NOT claim all 99 allegations are verified or corrected, or that GPU/20k-episode training passed.
'''.encode()
out=io.StringIO();writer=csv.writer(out,delimiter='\t',lineterminator='\n')
writer.writerow(('sha256','bytes','relative_path'))
for rel,content in sorted(entries.items()):writer.writerow((sha(content),len(content),rel))
entries['SHA256_MANIFEST.tsv']=out.getvalue().encode()
with ZipFile(OUTPUT,'w',compression=ZIP_DEFLATED,compresslevel=6,allowZip64=False) as z:
    for rel,data in sorted(entries.items()):z.writestr(NEW_PREFIX+rel,data)
with ZipFile(OUTPUT) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(entries)
    for required in ['SOURCE/tests/test_v386_w3_c01_ack_pending.py',
                     'SOURCE/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py',
                     'SOURCE/uav_network/algorithms/checkpoints/__init__.py',
                     'SOURCE/docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv']:
        assert NEW_PREFIX+required in z.namelist(),required
    assert any('UPSTREAM_PIN_OBJECTS/' in s for s in z.namelist())
assert OUTPUT.stat().st_size < 45*1024*1024,OUTPUT.stat().st_size
hashval=sha(OUTPUT.read_bytes())
OUTPUT.with_suffix('.zip.sha256').write_text(hashval+'  '+OUTPUT.name+'\n')
print(json.dumps({'file':str(OUTPUT),'bytes':OUTPUT.stat().st_size,'files':len(entries),
                  'sha256':hashval,'commit':head,'uavnetsim':pin},indent=2))
