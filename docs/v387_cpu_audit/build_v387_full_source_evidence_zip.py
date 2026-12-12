#!/usr/bin/env python3
"""Create self-contained V387 full source archive + original 97-claim ZIP and logs.

Run after git commit; for reproducibility a manifest hashes every archive entry.
"""
from __future__ import annotations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess, hashlib, io, csv, json, re
ROOT=Path(__file__).resolve().parents[2]
PARENT=Path('/home/aduy/Downloads/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210.zip')
AUDIT=Path('/home/aduy/Downloads/V386_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip')
OUTPUT=Path('/home/aduy/Downloads/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210.zip')
OLD_PREFIX='V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/'
NEW_PREFIX='V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/'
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
        else:entries['PRIOR_V386_'+rel]=prev.read(full)

# Every tracked source on the V386 branch, including code absent from the
# curated V385 archive. Do not include weights, checkpoints, render or git.
for raw in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).split(b'\0'):
    if not raw:continue
    rel=raw.decode();p=ROOT/rel
    if accept(rel) and p.is_file():entries['SOURCE/'+rel]=p.read_bytes()

# Ensure all newest logs and reports appear despite gitignore settings.
for p in sorted((ROOT/'docs/v387_cpu_audit').rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(ROOT).as_posix()
    if accept(rel):
        entries['SOURCE/'+rel]=p.read_bytes()
        if rel.startswith('docs/v387_cpu_audit/CPU_EVIDENCE/'):
            entries['CPU_EVIDENCE_V387/'+p.name]=p.read_bytes()
for p in sorted((ROOT/'tests').glob('test_v387*.py')):
    entries['SOURCE/'+p.relative_to(ROOT).as_posix()]=p.read_bytes()
input_zip_bytes=AUDIT.read_bytes()
entries['INPUT_ORIGINAL_V386_97_ISSUE_AUDIT.zip']=input_zip_bytes
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'third_party/UavNetSim',text=True).strip()
info={'branch':'audit/v387-v386-deep-cpu-fixes','commit':head,
    'baseline_v386':'46660f358b8f4c9e66582015c936a8feddd9c839','uavnetsim_pin':pin,
    'input_audit_zip_sha256':sha(input_zip_bytes),
    'source':'Curated full V386 source overlaid with V387 git-tracked source; original 97 issue audit ZIP and extracted 34 reports; pinned UavNetSim source',
    'scope':'97 audit claims; 13 CPU-tested fixes; 14 partial/research alternatives; 11 research undecided; 59 not independently verified',
    'gpu':'not tested: no CUDA driver','episode_convergence':'not tested; MATD3 4 worlds x 16 steps only',
    'regression_log':'SOURCE/docs/v387_cpu_audit/CPU_EVIDENCE/033_full_cpu_regression_v387_FINAL.log',
    'claim_matrix':'SOURCE/docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv'}
entries['BUILD_INFO.json']=json.dumps(info,indent=2,ensure_ascii=False).encode()
entries['README_DOWNLOAD.md']='# V387 complete code and CPU audit evidence\n\nSee `SOURCE/docs/v387_cpu_audit/FINAL_REPORT_V387_DEEP_CPU_FIXES_20261210.md` for the precise verification scope.\n\nFull 97-row source-audit matrix: `SOURCE/docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv`.\nPer-issue causes, proposals, evidence, limits: `SOURCE/docs/v387_cpu_audit/97_ISSUE_V387_CAUSES_TESTS_FIXES_AND_GAPS.md`.\nOriginal audit ZIP unmodified: `INPUT_ORIGINAL_V386_97_ISSUE_AUDIT.zip`, also extracted under `SOURCE/docs/v387_cpu_audit/ORIGINAL_AUDIT/`.\nUavNetSim pinned source and previous V386 evidence included. Recover upstream pin from inherited offline UPSTREAM_PIN_OBJECTS pack.\nRun tests inside SOURCE/: `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" python -m pytest -q tests/test_v387_*.py`.\nFull test suite and SHA-locked ancestor excludes logged in `SOURCE/docs/v387_cpu_audit/CPU_EVIDENCE/029_full_cpu_regression_command.json`.\nThis does NOT claim 97 fixes, GPU parity, full 20k training, or SimPy trace equivalence.\n'.encode()
out=io.StringIO();writer=csv.writer(out,delimiter='\t',lineterminator='\n')
writer.writerow(('sha256','bytes','relative_path'))
for rel,content in sorted(entries.items()):writer.writerow((sha(content),len(content),rel))
entries['SHA256_MANIFEST.tsv']=out.getvalue().encode()
with ZipFile(OUTPUT,'w',compression=ZIP_DEFLATED,compresslevel=6,allowZip64=False) as z:
    for rel,data in sorted(entries.items()):z.writestr(NEW_PREFIX+rel,data)
with ZipFile(OUTPUT) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(entries)
    for required in ['SOURCE/tests/test_v387_x3_c01_ack_no_starve.py',
                     'SOURCE/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py',
                     'SOURCE/uav_network/algorithms/checkpoints/__init__.py',
                     'SOURCE/docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv']:
        assert NEW_PREFIX+required in z.namelist(),required
    assert any('UPSTREAM_PIN_OBJECTS/' in s for s in z.namelist())
assert OUTPUT.stat().st_size < 45*1024*1024,OUTPUT.stat().st_size
hashval=sha(OUTPUT.read_bytes())
OUTPUT.with_suffix('.zip.sha256').write_text(hashval+'  '+OUTPUT.name+'\n')
print(json.dumps({'file':str(OUTPUT),'bytes':OUTPUT.stat().st_size,'files':len(entries),
                  'sha256':hashval,'commit':head,'uavnetsim':pin},indent=2))
