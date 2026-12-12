#!/usr/bin/env python3
"""Produce offline V385 full-source ZIP + all V382/V383/V384/V385 audit evidence.

Reproducible script with per-file SHA256, pinned source Git object pack, full
selected source allowlist, no model weights or oversized render/checkpoints.
"""
from __future__ import annotations
import csv,hashlib,io,json,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PRIOR=Path('/home/aduy/Downloads/V384_FULL_SOURCE_CPU_EVIDENCE_20261210.zip')
OUTPUT=Path('/home/aduy/Downloads/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210.zip')
ARCHIVE_ROOT='V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/'
OLD_ROOT='V384_FULL_SOURCE_CPU_EVIDENCE_20261210/'
ALLOWED=('.py','.yaml','.yml','.json','.toml','.md','.sh','.txt','.ini','.cfg','.csv')
EXCLUDE_SEGMENTS={'__pycache__','.git','logs','results','runs','.venv','images','videos','.pytest_cache'}

def sha(blob):return hashlib.sha256(blob).hexdigest()
def allowed(path):
    p=Path(path)
    return (p.suffix.lower() in ALLOWED and not any(x in EXCLUDE_SEGMENTS for x in p.parts)
            and not p.name.endswith(('.pt','.pth','.ckpt','.pkl','.mp4','.png')))

entries={}
with zipfile.ZipFile(PRIOR) as old:
    for fullname in old.namelist():
        if not fullname.startswith(OLD_ROOT) or fullname.endswith('/'):
            continue
        rel=fullname[len(OLD_ROOT):]
        if rel in ('BUILD_INFO.json','SHA256_MANIFEST.tsv','README_RESTORE_OFFLINE.md'):
            continue
        if rel.startswith('SOURCE/'):
            src=ROOT/rel[len('SOURCE/'):]
            entries[rel]=src.read_bytes() if src.is_file() else old.read(fullname)
        elif rel.startswith('CPU_EVIDENCE/'):
            entries['PRIOR_V384_'+rel]=old.read(fullname)
        else:
            entries[rel]=old.read(fullname)

# Add all tracked source files in the current V385 commit, including code
# absent from V384 curated archive, but avoid generated model files.
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).split(b'\x00')
for raw in tracked:
    if not raw:continue
    relative=raw.decode()
    candidate=ROOT/relative
    if allowed(relative) and candidate.is_file():entries['SOURCE/'+relative]=candidate.read_bytes()

# Newly authored source/tests/audit reports may not yet be committed.
for folder in ('docs/v385_cpu_reverification','tests'):
    for p in sorted((ROOT/folder).rglob('*')):
        if not p.is_file():continue
        relative=p.relative_to(ROOT).as_posix()
        if folder=='tests' and not p.name.startswith('test_v385'):continue
        if folder=='docs/v385_cpu_reverification' and p.name.startswith('._'):continue
        if (allowed(relative) or (folder.startswith('docs') and p.suffix=='.log')):
            entries['SOURCE/'+relative]=p.read_bytes()
            if relative.startswith('docs/v385_cpu_reverification/CPU_EVIDENCE/'):
                entries['CPU_EVIDENCE/'+p.name]=p.read_bytes()

# V382 original archive and upstream UavNetSim pinned objects are carried
# from V384 (whose ZIP CRC and SHA were independently verified on GitHub).
assert any(x.startswith('ORIGINAL_AUDIT/') for x in entries)
assert any(x.startswith('UPSTREAM_PIN_OBJECTS/') for x in entries)
assert any(x.startswith('SOURCE/third_party/UavNetSim/') for x in entries)
assert any(x.endswith('116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv') for x in entries)
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
metadata={'project':'UAV NETWORK V385 - CPU bounded bug fixes & open cause matrix',
    'baseline_v384':'56a1c547b4b8a95712bc6b9314d7ab70f43f529a',
    'v385_commit':commit,
    'uavnetsim_commit':'c2703f24eb58cdb557a5f67ded5c7b0368a964ed',
    'source':'All curated V384 source overlaid with V385 tracked source, V385 tests + reports',
    'evidence':'Original V382 audit ZIP, V383/V384 evidence, V385 116-row independent adjudication and 57-open claims',
    'scope':'CPU RED/GREEN and bounded smoke regression; CUDA/UavNetSim bit parity, 20k episode learning convergence not asserted',
    'historic_test_exclusions':'20 SHA-locked old-version ancestor tests, exact IDs in 009_full_regression_cmd.json',
    'excluded_heavy':'model weights/checkpoints, image/video, large traces, .git, pycache'}
entries['BUILD_INFO.json']=json.dumps(metadata,indent=2,ensure_ascii=False).encode()
entries['README_DOWNLOAD.md']='''# V385 full source and evidence\n\n1. Open `SOURCE/docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md`.\n2. Read `SOURCE/docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` for each of 116 claims.\n3. The 57 remaining issues have individual source locations, V382 proposed fix excerpts, and exact reason/proof gap in `OPEN_ISSUES_V385_ROOT_CAUSE_AND_FIX_PROPOSALS.md`.\n4. Original full V382 audit is preserved under ORIGINAL_AUDIT/.\n5. To verify the full pinned UavNetSim source in an extracted ZIP, open SOURCE/ and run `python docs/v384_cpu_reverification/restore_offline_uavnetsim_pin.py`; it reads UPSTREAM_PIN_OBJECTS/ one directory above SOURCE/. This restores Git metadata only for the 18 borrowed source blobs, not full upstream git history.\n6. Set `PYTHONPATH=$PWD/research/zhang_xue/src:$PWD` and run CPU pytest, excluding the 20 historical SHA-lock test IDs documented in 009_full_regression_cmd.json.\n\nThis evidence ZIP is not a 116/116-bugs-fixed certification. GPU tests were not executed.\n'''.encode()
mem=io.StringIO()
writer=csv.writer(mem,delimiter='\t',lineterminator='\n')
writer.writerow(['sha256','bytes','archive_relative_path'])
for rel,blob in sorted(entries.items()):
    writer.writerow([sha(blob),len(blob),rel])
entries['SHA256_MANIFEST.tsv']=mem.getvalue().encode()
with zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=False) as out:
    for relative,content in sorted(entries.items()):out.writestr(ARCHIVE_ROOT+relative,content)
with zipfile.ZipFile(OUTPUT) as z:
    bad=z.testzip();assert bad is None,bad
    assert len(z.namelist())==len(entries)
assert OUTPUT.stat().st_size<45*1024*1024,OUTPUT.stat().st_size
checksum=sha(OUTPUT.read_bytes())
OUTPUT.with_suffix('.zip.sha256').write_text(checksum+'  '+OUTPUT.name+'\n')
print(json.dumps({'file':str(OUTPUT),'bytes':OUTPUT.stat().st_size,
                  'files':len(entries),'sha256':checksum,'commit':commit},indent=2))
